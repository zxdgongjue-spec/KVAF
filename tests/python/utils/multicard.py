"""Coordinate a sustained Get graph worker with the multi-device controller."""

import json
import time
from functools import partial

from .get_graph import captured_get_nodes
from .get_options import parallelism_field
from .gather_profile_link import PROFILE_EDGE_FRACTION


def run_worker(kvaf, torch, args, runtime, execution, output,
               make_plan, submit, check_output, collect_profile=None, begin_profile=None):
    if args.kernel_profile and collect_profile is None:
        raise ValueError("profiled multi-card worker requires a profile collector")
    linked = args.kernel_profile and args.backend == "gather_read"
    if linked and begin_profile is None:
        raise ValueError("linked Gather profiling requires a pre-measurement watermark")
    control = args.contention_control_dir
    device = args.device_id
    stream = torch.npu.current_stream()
    plans = [make_plan() for _ in range(args.contention_graph_calls)]
    submit(plans[0], stream, execution.get_kwargs)
    execution.complete_async_get(runtime)
    nodes = [(output, partial(submit, plan, stream)) for plan in plans]
    print(f"MULTICARD_GRAPH_CAPTURE_BEGIN backend={args.backend} calls={len(nodes)}", flush=True)
    with captured_get_nodes(args, runtime, torch, kvaf, execution, stream, nodes) as (graph, leases):
        print("MULTICARD_GRAPH_CAPTURE_DONE", flush=True)
        graph.replay()
        graph.synchronize()
        check_output(plans[-1], leases[-1])
        for _ in range(args.warmup):
            graph.replay()
            graph.synchronize()

        profile_start = begin_profile(leases[-1]) if linked else None
        stable = dict(first=0, last=0)
        print(f"MULTICARD_READY device={device}", flush=True)
        (control / f"ready_{device}").touch()
        while not (control / "start.json").exists():
            if (control / "abort").exists():
                raise RuntimeError("multi-card run aborted before start")
            time.sleep(0.02)
        window = json.loads((control / "start.json").read_text())
        margin = (window["stop"] - window["start"]) * PROFILE_EDGE_FRACTION
        stable_begin, stable_end = window["start"] + margin, window["stop"] - margin
        remaining = window["start"] - time.monotonic()
        if remaining > 0:
            time.sleep(remaining)
        begin = time.monotonic()
        batches = 0
        while (replay_begin := time.monotonic()) < window["stop"]:
            if (control / "abort").exists():
                raise RuntimeError("multi-card run aborted during measurement")
            graph.replay()
            graph.synchronize()
            batches += 1
            if linked:
                replay_end = time.monotonic()
                if replay_begin >= stable_begin and replay_end <= stable_end:
                    if not stable["first"]:
                        stable.update(first=batches, host_start=replay_begin)
                    stable.update(last=batches, host_end=replay_end)
        end = time.monotonic()
        if not batches:
            raise RuntimeError("worker missed the measurement window")
        check_output(plans[-1], leases[-1])
        graph.validated = True
        calls = batches * len(plans)
        payload_bytes = calls * args.miss_count * args.token_bytes
        result = {
            "device": device, "backend": args.backend, "graph_api": args.graph_api,
            "start": begin, "end": end, "calls": calls, "payload_bytes": payload_bytes,
            "bandwidth_GBps": payload_bytes / (end - begin) / 1e9,
            "graph_calls": len(plans), "graphs": 1, "batches": batches, "verified": True,
            "request_length": args.request_length, "miss_count": args.miss_count,
            parallelism_field(args.backend): args.parallelism,
            "profiling_enabled": args.kernel_profile,
            "gather_data_mode": getattr(args, "gather_data_mode", "live"),
            "gather_dst_sge_mode": getattr(args, "gather_dst_sge_mode", "token"),
            "fixed_request_plan": getattr(args, "fixed_request_plan", False),
            "execution_mode": args.execution_mode,
        }
        if args.backend == "aiv":
            result["jettys_per_core"] = args.jettys_per_core
            result["max_inflight_total"] = args.max_inflight_total
        if args.kernel_profile:
            # Keep the timed replay loop free of Host readback. The final
            # node's lease is still alive and no later replay overwrites it.
            if linked:
                measurement = dict(profile_start=profile_start, stable_replays=stable,
                                   window=window, batches=batches)
                result.update(collect_profile(leases[-1], measurement=measurement))
            else:
                result.update(collect_profile(leases[-1]))
    args.contention_result.write_text(json.dumps(result, indent=2) + "\n")
    print("MULTICARD_RESULT " + " ".join(f"{k}={v}" for k, v in result.items()), flush=True)
