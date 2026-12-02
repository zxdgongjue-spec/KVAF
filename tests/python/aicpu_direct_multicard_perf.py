#!/usr/bin/env python3
"""Compare single-card and concurrent AICPU URMA direct GET for identical tensors."""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import sys
import time

from aicpu_gather_ranges_perf import MAX_REQUESTS, MIB
from batch_get_multicard_perf import await_window, run_window
from batch_get_ranges_perf import U32, percentile, summarize
from npu_eids import parse_npu_eids
from test_npu_batch_get_ranges import pattern


DEFAULT_TENSOR_BYTES = [646144, 124059648, 248119296, 682328064]
DEVICE_METRICS = (
    "device_kernel_us", "device_read_worker_max_us", "device_read_setup_us",
    "device_wr_build_us", "device_post_us", "device_cq_wait_us",
)


def tensor_ranges(payload_bytes, slot_bytes):
    offsets = list(range(0, payload_bytes, slot_bytes))
    return offsets, [min(slot_bytes, payload_bytes - offset) for offset in offsets]


def run_worker(config_path, directory, device_id):
    import torch
    import torch_npu  # noqa: F401
    import kvaf

    config = json.loads(config_path.read_text())
    slot_bytes, payload_bytes = config["slot_bytes"], config["payload_bytes"]
    offsets, lengths = tensor_ranges(payload_bytes, slot_bytes)
    keys = list(range(len(lengths)))
    torch.npu.set_device(device_id)
    device = f"npu:{device_id}"
    stream = torch.npu.current_stream()
    source = torch.empty(payload_bytes, dtype=torch.uint8, device=device)
    output = torch.empty_like(source)
    for index, (offset, length) in enumerate(zip(offsets, lengths)):
        host = torch.frombuffer(bytearray(pattern(index + 1, length)), dtype=torch.uint8)
        source[offset:offset + length].copy_(host)
    metadata = (
        torch.arange(len(keys), dtype=torch.int32, device=device),
        torch.zeros(len(keys), dtype=torch.int64, device=device),
        torch.tensor(lengths, dtype=torch.int64, device=device),
        torch.tensor([len(keys)], dtype=torch.int32, device=device),
        torch.tensor(offsets, dtype=torch.int64, device=device),
    )
    stream.synchronize()
    runtime = kvaf.NpuRuntime("", 65535, 1, transport="urma", aicpu_batch_get_mode="direct",
                              allocation_mode="append_only",
                              device_id=device_id, npu_core_count=config["workers"],
                              npu_eids=parse_npu_eids(os.environ.get("KVAF_NPU_EIDS")))
    handle = None
    peer = config["peers"][str(device_id)]
    try:
        runtime.link_to(peer)
        runtime.initialize(len(keys) * slot_bytes, slot_bytes)
        if config["profile"] and not getattr(runtime, "supports_batch_get_ranges_profile", False):
            raise RuntimeError("--profile requires an updated AICPU URMA KVAF binding")
        runtime.batch_put(keys, source, offsets, lengths, stream=stream)
        handle = runtime.prepare_access_table(keys)
        table = runtime.access_table_view(handle, device="npu")

        def get(**kwargs):
            runtime.batch_get_ranges(table, *metadata, output, stream=stream, **kwargs)

        def verify():
            output.fill_(255)
            get()
            runtime.check_batch_get_ranges_status(stream)
            for index, (offset, length) in enumerate(zip(offsets, lengths)):
                actual = output[offset:offset + length].cpu().numpy().tobytes()
                if actual != pattern(index + 1, length):
                    raise AssertionError(f"readback mismatch at range {index} on {device}")

        verify()
        for _ in range(config["warmup"]):
            get()
            runtime.check_batch_get_ranges_status(stream)

        window = await_window(directory, device_id)
        abort = directory / "abort"
        start = time.monotonic()
        submits, completions = [], []
        while time.monotonic() < window["stop"]:
            if abort.exists():
                raise RuntimeError("concurrent measurement aborted")
            kwargs = {"profile_id": len(completions) + 1} if config["profile"] else {}
            begin = time.perf_counter_ns()
            get(**kwargs)
            submitted = time.perf_counter_ns()
            runtime.check_batch_get_ranges_status(stream)
            end = time.perf_counter_ns()
            submits.append(submitted - begin)
            completions.append(end - begin)
        end = time.monotonic()
        if not completions:
            raise RuntimeError("worker missed the measurement window")
        verify()

        calls = len(completions)
        transferred = calls * payload_bytes
        result = dict(device=device_id, peer=peer, start=start, end=end, calls=calls,
                      payload_bytes=transferred, tensor_bytes=payload_bytes,
                      ranges_per_get=len(keys), bandwidth_GBps=transferred / (end - start) / 1e9,
                      submit_p50_us=percentile(submits, .5) / 1000,
                      submit_p99_us=percentile(submits, .99) / 1000,
                      **summarize(completions, payload_bytes), verified=True)
        (directory / f"device_{device_id}.json").write_text(json.dumps(result, indent=2) + "\n")
    finally:
        failed = sys.exc_info()[0] is not None
        try:
            stream.synchronize()
            if handle is not None:
                runtime.release_access_table(handle)
        finally:
            try:
                runtime.shutdown()
            except Exception as error:
                if not failed:
                    raise
                print(f"AICPU_DIRECT_CLEANUP_FAILED {error}", file=sys.stderr)


def profile_summary(log_path, result):
    samples = {metric: [] for metric in DEVICE_METRICS}
    wqes = posts = 0
    with log_path.open(errors="replace") as log:
        for line in log:
            if "stage=kvaf.batch_get_ranges_profile edge=profile" not in line:
                continue
            fields = dict(field.split("=", 1) for field in line.split() if "=" in field)
            if not all(metric in fields for metric in DEVICE_METRICS):
                raise RuntimeError(f"rebuild KVAF with detailed GET profiling; see {log_path}")
            if (int(fields["get_id"]) != len(samples["device_kernel_us"]) + 1
                    or int(fields["payload_bytes"]) != result["tensor_bytes"]):
                raise RuntimeError(f"GET profile does not match the measured requests; see {log_path}")
            for metric, values in samples.items():
                values.append(float(fields[metric]))
            wqes += int(fields["read_wqes"])
            posts += int(fields["post_calls"])
    calls = result["calls"]
    kernel_total_us = sum(samples["device_kernel_us"])
    if (len(samples["device_kernel_us"]) != calls or kernel_total_us <= 0
            or wqes != calls * result["ranges_per_get"]):
        raise RuntimeError(f"incomplete or inconsistent GET profiles; see {log_path}")
    summary = dict(device_kernel_GBps=result["payload_bytes"] / kernel_total_us / 1000,
                   read_wqes_per_get=wqes / calls, post_calls_per_get=posts / calls)
    for metric, values in samples.items():
        summary[f"{metric[:-3]}_p50_us"] = percentile(values, .5)
        summary[f"{metric[:-3]}_p99_us"] = percentile(values, .99)
    return summary


def run_case(args, directory, config):
    directory.mkdir()
    config_path = directory / "config.json"
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    phases = (("solo", [args.single_device]), ("concurrent", args.devices))
    rows = []
    for phase, devices in phases:
        window_dir = directory / phase

        def worker_command(device):
            command = [sys.executable, str(Path(__file__).resolve()), str(args.build_dir),
                       "--worker", str(config_path), str(window_dir), str(device)]
            binding_dir = str(args.build_dir / "python")
            pythonpath = os.pathsep.join(filter(None, (binding_dir, os.environ.get("PYTHONPATH"))))
            return command, dict(os.environ, PYTHONPATH=pythonpath, PYTHONUNBUFFERED="1",
                                 DEVICE_ID=str(device))

        results = run_window(args, devices, window_dir, worker_command)
        for result in results:
            if args.profile:
                log = window_dir / f"device_{result['device']}.log"
                result.update(profile_summary(log, result))
            rows.append(dict(phase=phase, **result))
    solo, *concurrent = rows
    reference = next(result for result in concurrent if result["device"] == args.single_device)
    earliest = min(result["start"] for result in concurrent)
    latest = max(result["end"] for result in concurrent)
    span = latest - earliest
    overlap = max(0.0, min(result["end"] for result in concurrent)
                  - max(result["start"] for result in concurrent))
    summary = dict(
        tensor_bytes=config["payload_bytes"], ranges_per_get=solo["ranges_per_get"],
        reference_device=args.single_device, concurrent_cards=len(concurrent),
        solo_GBps=solo["bandwidth_GBps"], reference_concurrent_GBps=reference["bandwidth_GBps"],
        reference_retained_pct=100 * reference["bandwidth_GBps"] / solo["bandwidth_GBps"],
        concurrent_wall_GBps=sum(result["payload_bytes"] for result in concurrent) / span / 1e9,
        overlap_pct=100 * overlap / span,
    )
    if args.profile:
        summary.update(
            solo_kernel_GBps=solo["device_kernel_GBps"],
            reference_concurrent_kernel_GBps=reference["device_kernel_GBps"],
        )
    print("AICPU_DIRECT_COMPARE " + " ".join(f"{key}={value}" for key, value in summary.items()),
          flush=True)
    return summary, rows


def write_csv(path, rows):
    with path.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build_dir", type=Path, help="KVAF NPU build directory")
    parser.add_argument("--devices", type=int, nargs="+", default=list(range(8)))
    parser.add_argument("--single-device", type=int, help="reference device; defaults to first in --devices")
    parser.add_argument("--peers", nargs="+", help="one shared endpoint or one per device in --devices order; "
                        "default 127.0.0.1:(34555 + device ID)")
    parser.add_argument("--tensor-bytes", type=int, nargs="+", default=DEFAULT_TENSOR_BYTES,
                        help="one independent single-vs-concurrent comparison per byte size")
    parser.add_argument("--slot-bytes", type=int, default=4 * MIB)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=2)
    parser.add_argument("--seconds", type=float, default=5, help="measurement window per phase and size")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--ready-timeout", type=float, default=300)
    parser.add_argument("--output", type=Path, help="new directory for CSVs, worker logs and settings")
    parser.add_argument("--profile", action="store_true", help="enable native device diagnostics; "
                        "run separately for baseline bandwidth to avoid profiling overhead")
    parser.add_argument("--dry-run", action="store_true", help="print the planned comparisons without an NPU")
    parser.add_argument("--worker", nargs=3, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker is not None:
        config, directory, device = args.worker
        run_worker(Path(config), Path(directory), int(device))
        return

    if len(set(args.devices)) != len(args.devices) or len(args.devices) < 2 or min(args.devices) < 0:
        parser.error("--devices requires at least two distinct nonnegative device IDs")
    if args.single_device is None:
        args.single_device = args.devices[0]
    if args.single_device not in args.devices:
        parser.error("--single-device must be listed in --devices")
    if not 0 < args.slot_bytes <= U32 or any(
            not 0 < size <= min(U32, MAX_REQUESTS * args.slot_bytes) for size in args.tensor_bytes):
        parser.error("slot and tensor sizes must be positive, fit uint32, and use at most 65536 ranges")
    if len(set(args.tensor_bytes)) != len(args.tensor_bytes):
        parser.error("--tensor-bytes requires distinct sizes")
    if args.warmup < 0 or any(not math.isfinite(value) or value <= 0
                            for value in (args.seconds, args.ready_timeout)):
        parser.error("warmup must be nonnegative, and time limits must be finite and positive")
    peers = args.peers or [f"127.0.0.1:{34555 + device}" for device in args.devices]
    if len(peers) == 1:
        peers *= len(args.devices)
    if len(peers) != len(args.devices):
        parser.error("--peers takes one shared endpoint or one endpoint per device")
    args.build_dir = args.build_dir.resolve()
    if not args.dry_run and not (args.build_dir / "python" / "kvaf").is_dir():
        parser.error(f"KVAF Python binding not found under {args.build_dir / 'python'}")

    output = (args.output or Path(time.strftime("kvaf_aicpu_direct_%Y%m%d_%H%M%S"))).resolve()
    if not args.dry_run:
        output.mkdir()
    summaries, per_device = [], []
    for size in args.tensor_bytes:
        _, lengths = tensor_ranges(size, args.slot_bytes)
        config = dict(payload_bytes=size, slot_bytes=args.slot_bytes, workers=args.workers,
                      warmup=args.warmup, profile=args.profile, peers=dict(zip(args.devices, peers)),
                      reference_device=args.single_device, seconds=args.seconds)
        plan = dict(config, ranges_per_get=len(lengths), tail_bytes=lengths[-1])
        print("AICPU_DIRECT_PLAN " + json.dumps(plan), flush=True)
        if not args.dry_run:
            summary, rows = run_case(args, output / f"bytes_{size}", config)
            summaries.append(summary)
            per_device.extend(rows)
    if not args.dry_run:
        write_csv(output / "comparison.csv", summaries)
        write_csv(output / "devices.csv", per_device)
        print(f"AICPU_DIRECT_RESULTS path={output}", flush=True)


if __name__ == "__main__":
    main()
