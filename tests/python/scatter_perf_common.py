"""Scatter benchmark options, profiling, and CSV/JSON output."""
import csv
import json
import math
import os

CPU_MAGIC = 0x4B56414650524631
PROFILE_MAGIC = 0x4B56415343505232

SCATTER_CHUNK_ROWS = 1024
SCATTER_WINDOW_ROWS = 65_536
SCATTER_DEFAULT_JETTYS = 4
SCATTER_MAX_JETTYS = 32
PAYLOAD_TIMINGS = ("end_to_end_ns", "cpu_comm_ns", "cpu_write_ns",
                   "aiv_body_ns", "aiv_wall_ns", "aiv_scatter_ns")
LAST_WINDOW_PAYLOAD_TIMINGS = tuple("last_window_" + key for key in PAYLOAD_TIMINGS[1:])
WINDOW_PROFILE_FIELDS = ("profile_window_count", "profile_window_rows", "profile_payload_bytes", "wire_sequence")
HOST_TIMINGS = (
    "host_binding_ns", "host_tensor_metadata_ns", "host_stream_resolve_ns",
    "host_native_ns", "host_runtime_validation_ns", "host_operator_ns",
    "host_launch_ns", "host_status_copy_enqueue_ns",
    "host_stream_sync_ns", "host_status_validate_ns",
)

# Stable compact layout, including for baseline-only or profiled-only runs.
# Raw ns, worker cycles and less common diagnostics remain in the JSON report.
CSV_COLUMNS = (
    "phase", "iteration", "sequence", "cores", "pipeline",
    "request_length", "miss_count", "token_bytes", "payload_bytes",
    "end_to_end_us", "end_to_end_gbps", "cpu_comm_us", "cpu_comm_gbps",
    "aiv_build_notify_us", "aiv_scatter_us", "aiv_scatter_gbps",
    "cpu_write_us", "cpu_write_gbps", "aiv_body_us", "aiv_body_gbps",
    "aiv_wall_us", "aiv_wall_gbps", "aiv_input_wall_us", "aiv_notify_to_done_us",
    "aiv_scatter_tail_us", "aiv_ready_wait_us", "call_outside_aiv_us",
    "host_tensor_metadata_us", "host_launch_us", "host_status_copy_enqueue_us",
    "host_stream_sync_us", "host_python_dispatch_us",
    "jetty_cursors",
    "overlap_head_cq",
    "jettys_per_core", "cpu_jettys",
    "host_submit", "completion_scope",
    "host_call_us", "stream_sync_us", "device_sync_us",
    "calls_per_sample", "graph_total_us", "graph_payload_bytes", "graph_total_gbps",
    "sequence_first", "last_call_cpu_comm_us", "last_call_cpu_write_us",
    "last_call_aiv_wall_us", "last_call_aiv_scatter_us",
    *WINDOW_PROFILE_FIELDS,
    *(key[:-3] + suffix for key in LAST_WINDOW_PAYLOAD_TIMINGS for suffix in ("_us", "_gbps")),
    "last_window_aiv_input_wall_us", "last_window_aiv_build_notify_us", "last_window_aiv_notify_to_done_us",
    "last_window_aiv_scatter_tail_us", "last_window_aiv_ready_wait_us",
)


def resolve_scatter_options(parser, args):
    if args.jettys_per_core is None:
        per_core = os.environ.get("KVAF_SCATTER_JETTYS_PER_CORE")
        if per_core is not None:
            if per_core not in tuple(map(str, range(1, SCATTER_MAX_JETTYS + 1))):
                parser.error(f"KVAF_SCATTER_JETTYS_PER_CORE must be in 1..{SCATTER_MAX_JETTYS}")
            args.jettys_per_core = int(per_core)
    if args.jetty_cursors is None:
        value = os.environ.get("KVAF_SCATTER_JETTY_CURSORS", "0")
        if value not in ("0", "1"):
            parser.error("KVAF_SCATTER_JETTY_CURSORS must be 0 or 1")
        args.jetty_cursors = int(value)
    if args.jetty_cursors and not args.pipeline:
        parser.error("--jetty-cursors 1 requires --pipeline 1")
    if args.overlap_head_cq is None:
        overlap = os.environ.get("KVAF_SCATTER_OVERLAP_HEAD_CQ", "0")
        if overlap not in ("0", "1"):
            parser.error("KVAF_SCATTER_OVERLAP_HEAD_CQ must be 0 or 1")
        args.overlap_head_cq = int(overlap)


def scatter_payload_jettys(args):
    return args.cores * args.jettys_per_core if args.jettys_per_core else SCATTER_DEFAULT_JETTYS


def payload_bytes_for_timing(sample, key):
    if key in PAYLOAD_TIMINGS:
        return sample["payload_bytes"]
    if key in LAST_WINDOW_PAYLOAD_TIMINGS:
        return sample["profile_payload_bytes"]
    return None


def sample_metrics(sample):
    """Add per-call us and payload GB/s to JSON and CSV, without double counting."""
    result = dict(sample)
    payload = result["payload_bytes"]
    if payload <= 0:
        raise ValueError("performance calls require a positive active payload")
    if "aiv_wall_ns" in result:
        # Subtract elapsed durations, never absolute Host/device timestamps.
        outside = result["end_to_end_ns"] - result["aiv_wall_ns"]
        if outside < 0:
            raise ValueError("AIV wall time exceeds synchronous call; check the counter frequency")
        result["call_outside_aiv_ns"] = outside
    if "host_binding_ns" in result:
        # Both are Host durations. The difference includes Python/pybind entry,
        # overload dispatch and the return path outside BatchGetImpl's timer.
        # Async enqueue + external synchronization measures a shorter binding
        # call than the whole sample. Do not mislabel the external device wait
        # as Python dispatch. Existing synchronous callers use the old default.
        outside = result.get("host_call_ns", result["end_to_end_ns"]) - result["host_binding_ns"]
        if outside < 0:
            raise ValueError("binding time exceeds the measured BatchGet call")
        result["host_python_dispatch_ns"] = outside
    for key, value in list(result.items()):
        if key.endswith("_ns"):
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"invalid duration: {key}")
            result[key[:-3] + "_us"] = value / 1000.0
    for key in (*PAYLOAD_TIMINGS, *LAST_WINDOW_PAYLOAD_TIMINGS):
        if key in result:
            if result[key] <= 0:
                raise ValueError(f"payload duration must be positive: {key}")
            result[key[:-3] + "_gbps"] = payload_bytes_for_timing(result, key) / result[key]
    return result


def write_results(args, report):
    for samples in report["samples"].values():
        if any(sample["payload_bytes"] != args.miss_count * args.token_bytes for sample in samples):
            raise ValueError("sample payload does not match this call's active miss-count")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=CSV_COLUMNS)
            writer.writeheader()
            config = report["config"]
            submission = {key: config.get(key, "") for key in ("host_submit", "completion_scope")}
            for phase, samples in report["samples"].items():
                for sample in samples:
                    values = dict(phase=phase, cores=args.cores, jetty_cursors=args.jetty_cursors,
                                  overlap_head_cq=args.overlap_head_cq,
                                  jettys_per_core=args.jettys_per_core or "",
                                  cpu_jettys=scatter_payload_jettys(args),
                                  request_length=args.request_length,
                                  miss_count=args.miss_count, token_bytes=args.token_bytes,
                                  **submission, **sample_metrics(sample))
                    values.setdefault("pipeline", args.pipeline)
                    values.setdefault("calls_per_sample", config.get("calls_per_sample", 1))
                    row = {}
                    for key in CSV_COLUMNS:
                        value = values.get(key, "")
                        if value != "" and key.endswith("_us"):
                            value = f"{value:.3f}"
                        elif value != "" and key.endswith("_gbps"):
                            value = f"{value:.6f}"
                        row[key] = value
                    writer.writerow(row)


def profile_metrics(records, cores, requests, token_bytes, clock_mhz):
    """Validate and report the last Scatter window, keeping clock domains separate."""
    if not math.isfinite(clock_mhz) or clock_mhz <= 0:
        raise ValueError("AIV counter frequency must be positive and finite")
    if len(records) != cores or [r["core"] for r in records] != list(range(cores)):
        raise ValueError("profile core count/order mismatch")
    sequence = records[0]["sequence"]
    windows = max(1, (requests + SCATTER_WINDOW_ROWS - 1) // SCATTER_WINDOW_ROWS)
    window_rows = requests - (windows - 1) * SCATTER_WINDOW_ROWS
    wire_sequence = records[0].get("wire_sequence", sequence)
    pipeline = records[0].get("pipeline", 0)
    for core, r in enumerate(records):
        expected_requests = window_rows * (core + 1) // cores - window_rows * core // cores
        if (r["magic"] != PROFILE_MAGIC or not sequence or r["sequence"] != sequence
                or r.get("window_count", 1) != windows or r.get("wire_sequence", sequence) != wire_sequence
                or r["requests"] != expected_requests or r["bytes"] != expected_requests * token_bytes):
            raise ValueError("profile sequence/magic/payload mismatch")
        if not 0 < r["start_cycle"] <= r["inputs_ready_cycle"] <= r["done_cycle"] <= r["finish_cycle"]:
            raise ValueError("invalid AIV timeline")
        if r.get("pipeline", 0) != pipeline or pipeline not in (0, 1):
            raise ValueError("inconsistent scatter pipeline mode")
        if pipeline or "scatter_cycles" in r:
            start, finish = r.get("scatter_start_cycle", 0), r.get("scatter_finish_cycle", 0)
            active, waiting = r.get("scatter_cycles", 0), r.get("ready_wait_cycles", 0)
            if expected_requests:
                if not (r["inputs_ready_cycle"] <= start < finish <= r["finish_cycle"]
                        and 0 < active <= finish - start and r.get("scatter_chunks", 0) > 0):
                    raise ValueError("invalid scatter copy timeline")
            elif start or finish or active or r.get("scatter_chunks", 0):
                raise ValueError("idle core reported scatter copies")
            if waiting < 0 or active + waiting > r["finish_cycle"] - r["inputs_ready_cycle"]:
                raise ValueError("invalid scatter wait/copy accounting")
    cpu = records[0]
    if not cpu["inputs_ready_cycle"] <= cpu["notify_cycle"] <= cpu["done_cycle"]:
        raise ValueError("invalid notify timeline")
    if not wire_sequence or cpu["cpu_magic"] != (CPU_MAGIC ^ (wire_sequence << 32)):
        raise ValueError("CPU report missing; rebuild and restart CPU service")
    if not 0 < cpu["cpu_comm_ns"] <= cpu["cpu_write_ns"]:
        raise ValueError("invalid CPU communication window")
    for key in ("cpu_header_ns", "cpu_descriptor_ns", "cpu_post_ns", "cpu_cq_wait_ns"):
        if cpu[key] < 0:
            raise ValueError("negative CPU duration")
    ns_per_cycle = 1000.0 / clock_mhz
    first_start = min(r["start_cycle"] for r in records)
    last_finish = max(r["finish_cycle"] for r in records)
    result = {key: cpu[key] for key in ("cpu_header_ns", "cpu_descriptor_ns", "cpu_write_ns",
                                       "cpu_comm_ns", "cpu_post_ns", "cpu_cq_wait_ns")}
    result.update(
        sequence=sequence,
        pipeline=pipeline,
        aiv_body_ns=max(r["finish_cycle"] - r["start_cycle"] for r in records) * ns_per_cycle,
        aiv_input_ns=max(r["inputs_ready_cycle"] - r["start_cycle"] for r in records) * ns_per_cycle,
        aiv_build_notify_ns=(cpu["notify_cycle"] - cpu["inputs_ready_cycle"]) * ns_per_cycle,
        aiv_notify_to_done_ns=(cpu["done_cycle"] - cpu["notify_cycle"]) * ns_per_cycle,
        aiv_scatter_ns=max(r.get("scatter_cycles", r["finish_cycle"] - r["done_cycle"])
                           for r in records) * ns_per_cycle,
        # All AIV timestamps use the same system counter. These wall intervals
        # form a non-overlapping timeline even when worker launches are skewed.
        aiv_wall_ns=(last_finish - first_start) * ns_per_cycle,
        aiv_input_wall_ns=(cpu["inputs_ready_cycle"] - first_start) * ns_per_cycle,
        aiv_scatter_tail_ns=(last_finish - cpu["done_cycle"]) * ns_per_cycle,
        aiv_launch_skew_ns=(max(r["start_cycle"] for r in records) - first_start) * ns_per_cycle,
    )
    if all("ready_wait_cycles" in r for r in records):
        result["aiv_ready_wait_ns"] = max(r["ready_wait_cycles"] for r in records) * ns_per_cycle
    if windows > 1:
        result = {("last_window_" + key if key.endswith("_ns") else key): value
                  for key, value in result.items()}
    result.update(profile_window_count=windows, profile_window_rows=window_rows,
                  profile_payload_bytes=window_rows * token_bytes, wire_sequence=wire_sequence)
    host = cpu.get("host_profile")
    if host is not None:
        if any(key not in host or not math.isfinite(host[key]) or host[key] < 0
               for key in HOST_TIMINGS):
            raise ValueError("invalid or incomplete Host profile")
        # Prepared submissions measure the actual submission, not setup.
        # Prepared submissions read Tensor metadata once during setup. The
        # stream timer still includes torch_npu's required Host-queue fence.
        if any(host[key] <= 0 for key in ("host_binding_ns", "host_native_ns", "host_operator_ns")):
            raise ValueError("Host profile missing; rebuild Runtime, binding and Host together")
        if not host["host_operator_ns"] <= host["host_native_ns"] <= host["host_binding_ns"]:
            raise ValueError("invalid Host profile containment")
        result.update({key: host[key] for key in HOST_TIMINGS})
    return result
