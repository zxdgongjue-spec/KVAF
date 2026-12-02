"""Coordinate a sustained Get graph worker with the multi-device controller."""

import json
import time
from functools import partial

from .get_graph import captured_get_nodes
from .get_options import parallelism_field


def run_worker(kvaf, torch, args, runtime, execution, output,
               make_plan, submit, check_output, *, write_profiles=None):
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

        print(f"MULTICARD_READY device={device}", flush=True)
        (control / f"ready_{device}").touch()
        while not (control / "start.json").exists():
            if (control / "abort").exists():
                raise RuntimeError("multi-card run aborted before start")
            time.sleep(0.02)
        window = json.loads((control / "start.json").read_text())
        remaining = window["start"] - time.monotonic()
        if remaining > 0:
            time.sleep(remaining)
        begin = time.monotonic()
        batches = 0
        last_replay_ns = 0
        while time.monotonic() < window["stop"]:
            if (control / "abort").exists():
                raise RuntimeError("multi-card run aborted during measurement")
            replay_start_ns = time.perf_counter_ns() if write_profiles is not None else 0
            graph.replay()
            graph.synchronize()
            if write_profiles is not None:
                last_replay_ns = time.perf_counter_ns() - replay_start_ns
            batches += 1
        end = time.monotonic()
        if not batches:
            raise RuntimeError("worker missed the measurement window")
        check_output(plans[-1], leases[-1])
        graph.validated = True
        calls = batches * len(plans)
        repeats = getattr(args, "aicpu_read_repeats", 1)
        payload_bytes = calls * args.miss_count * args.token_bytes * repeats
        result = {
            "device": device, "backend": args.backend, "graph_api": args.graph_api,
            "start": begin, "end": end, "calls": calls, "payload_bytes": payload_bytes,
            "bandwidth_GBps": payload_bytes / (end - begin) / 1e9,
            "graph_calls": len(plans), "graphs": 1, "batches": batches, "verified": True,
            "request_length": args.request_length, "miss_count": args.miss_count,
            parallelism_field(args.backend): args.parallelism,
            "profiling_enabled": write_profiles is not None,
            "execution_mode": args.execution_mode,
        }
        if args.backend == "aiv":
            result["jettys_per_core"] = args.jettys_per_core
        if getattr(args, "aicpu_read_only", False):
            sgl_size = args.gather_sgl_size or 6
            result.update(aicpu_read_only=True, gather_sgl_size=sgl_size,
                          max_data_wr_bytes=sgl_size * args.token_bytes,
                          aicpu_read_repeats=repeats, payload_bytes_per_call=args.miss_count * args.token_bytes * repeats)
        if write_profiles is not None:
            result.update(profile_scope="last_graph_replay", profiled_graph_calls=len(leases),
                          last_replay_host_ns=last_replay_ns,
                          last_replay_host_GBps=payload_bytes / batches / last_replay_ns,
                          profile_dir=write_profiles(leases))
    args.contention_result.write_text(json.dumps(result, indent=2) + "\n")
    print("MULTICARD_RESULT " + " ".join(f"{k}={v}" for k, v in result.items()), flush=True)
