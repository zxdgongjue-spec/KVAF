#!/usr/bin/env python3
"""Gather performance comparison: edit the configuration below, then run on NPU.

Device/core selection, service/kernel paths, output layout and optional SGE
coalescing use environment variables. Request tensors are prepared once and
reused; CPU source requests remain fixed and random across all output layouts.
"""
from __future__ import annotations

# ---- Edit benchmark settings here. ------------------------------------------
TOKEN_BYTES = 656
REQUEST_COUNT = 8192            # All requests are active.
WARMUP = 20                     # Excluded from performance results.
ITERATIONS = 100                # Profile OFF samples; 0 skips E2E for profile debugging.
PROFILE_SAMPLES = 10            # Profile ON: diagnostic stage samples, separately.
TABLE_CAPACITY = 16_384         # Number of remote source blocks.
TOKENS_PER_BLOCK = 128
GATHER_SGL_SIZE = 5             # Supported range: 1..6.
SEED = 20261030
PROFILE_CLOCK_MHZ = 1000        # Confirmed Ascend 950DT; A2/A3 use 50 (GetSystemCycle).
POPULATE_CHUNK_ENTRIES = 128    # Setup only; does not change BatchGet request size.
CSV_OUTPUT_DIR = "gather-perf-results"  # Relative to the working directory.
RUN_LABEL = "gather_prepared_prefix"  # KVAF_AIV_GATHER_CHUNK_BYTES=0 selects the AIV-only baseline.
# ---------------------------------------------------------------------------

import argparse
import csv
import math
import os
import statistics
import subprocess
import sys
import time
import uuid
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta, timezone
from pathlib import Path

from aiv_batch_get_common import kernel_paths, shutdown_runtime
from utils.get_graph import validate_aiv_gather_scatter_graphs


GATHER_WINDOW_ROWS = 65_536
STAGE_BOUNDARIES = (
    ("input", "kernel_start_cycle", "input_done_cycle"),
    ("descriptor", "input_done_cycle", "descriptor_done_cycle"),
    ("publish", "descriptor_done_cycle", "notify_done_cycle"),
    ("wait_cpu", "notify_done_cycle", "ack_done_cycle"),
    ("read", "ack_done_cycle", "read_done_cycle"),
    ("finalize", "read_done_cycle", "kernel_finish_cycle"),
    ("total", "kernel_start_cycle", "kernel_finish_cycle"),
)
HOST_FIELDS = (
    "prepare_ns", "launch_ns", "status_enqueue_ns", "wait_ns", "finish_ns", "total_ns",
)
COUNTERS = (
    "data_wrs", "ack_queries", "data_wqebbs", "data_doorbells",
    "data_cq_wait_cycles", "read_build_cycles", "ready_queries", "ready_wait_cycles",
    "pipeline_chunk_bytes", "first_read_ready_bytes", "read_vf_calls",
    "prepare_ahead", "cooperative_chunks", "prepare_ahead_wrs", "prepare_ahead_cycles",
)


def configured_chunk_bytes() -> int:
    value = os.environ.get("KVAF_AIV_GATHER_CHUNK_BYTES", "") or "131072"
    if not value.isascii() or not value.isdecimal():
        raise ValueError("KVAF_AIV_GATHER_CHUNK_BYTES must be 0 or a uint32 multiple of 64")
    chunk = int(value)
    if chunk > (1 << 32) - 1 or (chunk and chunk % 64):
        raise ValueError("KVAF_AIV_GATHER_CHUNK_BYTES must be 0 or a uint32 multiple of 64")
    return chunk


def configured_cooperative_chunks() -> int:
    value = os.environ.get("KVAF_AIV_GATHER_COOPERATIVE_CHUNKS", "0") or "0"
    if not value.isascii() or not value.isdecimal():
        raise ValueError("KVAF_AIV_GATHER_COOPERATIVE_CHUNKS must be an unsigned integer")
    count = int(value)
    if configured_first_chunk_divisor():
        if not 1 <= count <= 32:
            raise ValueError("COOPERATIVE_CHUNKS must be 1..32 with FIRST_CHUNK_DIVISOR>=2")
    elif count not in (0, 2, 4, 8, 16, 32):
        raise ValueError("KVAF_AIV_GATHER_COOPERATIVE_CHUNKS must be 0/2/4/8/16/32 in equal mode")
    return count


def configured_prepare_ahead() -> int:
    value = os.environ.get("KVAF_AIV_GATHER_PREPARE_AHEAD", "")
    if value not in ("", "0", "1"):
        raise ValueError("KVAF_AIV_GATHER_PREPARE_AHEAD must be 0 or 1")
    return int(value) if value else int(bool(configured_cooperative_chunks()))


def configured_first_chunk_divisor() -> int:
    value = os.environ.get("KVAF_AIV_GATHER_FIRST_CHUNK_DIVISOR", "0") or "0"
    if not value.isascii() or not value.isdecimal() or not 0 <= int(value) <= (1 << 32) - 1 or int(value) == 1:
        raise ValueError("KVAF_AIV_GATHER_FIRST_CHUNK_DIVISOR must be 0 or a uint32 >=2")
    return int(value)


def profile_stage_cycles(lane: Mapping[str, object]) -> dict[str, int]:
    """Descriptor publication, CPU work and chunk READs may overlap."""
    pipeline = int(lane.get("pipeline_chunk_bytes", 0)) != 0
    durations = {}
    for name, begin, end in STAGE_BOUNDARIES:
        first, last = int(lane[begin]), int(lane[end])
        if name == "publish":
            first = min(first, last)  # A head notify may precede the descriptor tail.
        elif pipeline and name == "read":
            first = int(lane["first_read_submit_cycle"])
        elif pipeline and name == "finalize":
            first = max(first, int(lane["ack_done_cycle"]))
        if first < 0 or last < first:
            raise ValueError(f"invalid {name} profile timestamp order")
        durations[name] = last - first
    if pipeline:
        notify, ready, submit, read, ack, finish = (
            int(lane[key]) for key in ("notify_done_cycle", "first_ready_cycle",
                "first_read_submit_cycle", "read_done_cycle", "ack_done_cycle", "kernel_finish_cycle"))
        if not notify <= ready <= submit <= read <= finish or not notify <= ack <= finish:
            raise ValueError("invalid overlapping gather profile timestamp order")
        if not 0 < int(lane.get("first_read_ready_bytes", 0)) <= int(lane["requests"]) * TOKEN_BYTES:
            raise ValueError("invalid first READ ready prefix")
    return durations


def validate_config(cores: int, request_count: int = REQUEST_COUNT, warmup: int = WARMUP,
                    iterations: int = ITERATIONS, profile_samples: int = PROFILE_SAMPLES) -> None:
    """Reject invalid shapes before allocating memory or connecting to the CPU."""
    cooperative = configured_cooperative_chunks()
    prepare = configured_prepare_ahead()
    if cooperative and (not prepare or not configured_chunk_bytes()):
        raise ValueError("COOPERATIVE_CHUNKS requires PREPARE_AHEAD=1 and nonzero CHUNK_BYTES")
    configured_chunk_bytes()
    for name in ("KVAF_AIV_GATHER_SHARD_PIPELINE", "KVAF_AIV_GATHER_PACKED_POSTS",
                 "KVAF_AIV_GATHER_PROGRESS_MODE"):
        if os.environ.get(name):
            raise ValueError(f"{name} has been removed; unset it and use PREPARE_AHEAD / COOPERATIVE_CHUNKS")
    if (os.environ.get("KVAF_GATHER_TRUSTED_INPUTS", "1") or "1") not in ("0", "1"):
        raise ValueError("KVAF_GATHER_TRUSTED_INPUTS must be 0 or 1")
    positive = {
        "TOKEN_BYTES": TOKEN_BYTES, "REQUEST_COUNT": request_count,
        "TABLE_CAPACITY": TABLE_CAPACITY,
        "TOKENS_PER_BLOCK": TOKENS_PER_BLOCK,
        "POPULATE_CHUNK_ENTRIES": POPULATE_CHUNK_ENTRIES,
    }
    for name, value in positive.items():
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    for name, value in {"WARMUP": warmup, "ITERATIONS": iterations,
                        "PROFILE_SAMPLES": profile_samples}.items():
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise ValueError(f"{name} must be a non-negative integer")
    if iterations == 0 and profile_samples == 0:
        raise ValueError("ITERATIONS and PROFILE_SAMPLES cannot both be zero")
    if TOKEN_BYTES > 65535 or request_count > 0x7ffffffd:
        raise ValueError("TOKEN_BYTES must be <= 65535 and request-count must leave two guard rows")
    if TABLE_CAPACITY > (1 << 31) - 1:
        raise ValueError("TABLE_CAPACITY exceeds the DSA int32 directory range")
    if (TOKENS_PER_BLOCK - 1) * TOKEN_BYTES > (1 << 31) - 1:
        raise ValueError("token offsets must fit int32")
    if not 1 <= cores <= 8 or not 1 <= GATHER_SGL_SIZE <= 6:
        raise ValueError("KVAF_NPU_CORE_COUNT must be 1..8 and GATHER_SGL_SIZE 1..6")
    if prepare and TOKEN_BYTES * GATHER_SGL_SIZE > 65536:
        raise ValueError("PREPARE_AHEAD requires TOKEN_BYTES * GATHER_SGL_SIZE <= 65536")
    layout = os.environ.get("KVAF_GATHER_OUTPUT_LAYOUT", "random")
    if layout not in ("random", "segmented", "contiguous"):
        raise ValueError("KVAF_GATHER_OUTPUT_LAYOUT must be random, segmented or contiguous")
    if layout == "segmented" and TOKEN_BYTES * GATHER_SGL_SIZE > 65536:
        raise ValueError("segmented output requires TOKEN_BYTES * GATHER_SGL_SIZE <= 65536")
    coalesce = os.environ.get("KVAF_AIV_GATHER_COALESCE_SGES", "0") or "0"
    if coalesce not in ("0", "1"):
        raise ValueError("KVAF_AIV_GATHER_COALESCE_SGES must be 0 or 1")
    if coalesce == "1" and (layout == "random" or TOKEN_BYTES * GATHER_SGL_SIZE > 65536):
        raise ValueError("coalesced gather requires segmented/contiguous output and TOKEN_BYTES * SGL <= 65536")
    if not isinstance(SEED, int) or isinstance(SEED, bool) or not 0 <= SEED < 1 << 63:
        raise ValueError("SEED must be an integer in [0, 2**63)")
    if PROFILE_CLOCK_MHZ is not None and (
        isinstance(PROFILE_CLOCK_MHZ, bool)
        or not isinstance(PROFILE_CLOCK_MHZ, (int, float))
        or not math.isfinite(PROFILE_CLOCK_MHZ)
        or PROFILE_CLOCK_MHZ <= 0
    ):
        raise ValueError("PROFILE_CLOCK_MHZ must be None or a verified positive frequency")
    if not isinstance(CSV_OUTPUT_DIR, str) or not CSV_OUTPUT_DIR.strip():
        raise ValueError("CSV_OUTPUT_DIR must be a non-empty directory path")
    if not isinstance(RUN_LABEL, str):
        raise ValueError("RUN_LABEL must be a string")


def make_output_rows(requests: int, cores: int, sgl: int, layout: str, randperm) -> list[int]:
    """Keep guard rows untouched; shuffle whole WQE destinations, retaining tails."""
    if layout == "random":
        return [row + 1 for row in randperm(requests)]
    rows = list(range(1, requests + 1))
    if layout == "segmented":
        starts = []
        for core in range(cores):
            first, last = requests * core // cores, requests * (core + 1) // cores
            starts.extend(range(first, last - sgl + 1, sgl))
        # Full segments can move across lanes; partial tails keep their rows.
        for target, index in zip(starts, randperm(len(starts))):
            source = starts[index]
            rows[target:target + sgl] = range(source + 1, source + sgl + 1)
    return rows


def check_coalesced_profile(profile) -> None:
    for lane in profile["cores"]:
        wrs = (int(lane["requests"]) + GATHER_SGL_SIZE - 1) // GATHER_SGL_SIZE
        if int(lane["data_wrs"]) != wrs or int(lane["data_wqebbs"]) != wrs:
            raise RuntimeError("SGE coalescing did not preserve READ count / emit one WQEBB per READ; "
                               "rebuild and deploy both gather Host and kernel")


def check_progress_profile(profile) -> None:
    divisor = configured_first_chunk_divisor()
    if not divisor:
        return
    for lane in profile["cores"]:
        total = int(lane["requests"]) * TOKEN_BYTES
        if not total:
            continue
        first = min(total, ((total + divisor - 1) // divisor + 63) // 64 * 64)
        tails = configured_cooperative_chunks()
        tail = max(64, ((total - first + tails - 1) // tails + 63) // 64 * 64)
        if (int(lane["pipeline_chunk_bytes"]) != tail or
                int(lane["cooperative_chunks"]) != tails or int(lane["prepare_ahead"]) != 1):
            raise RuntimeError("mixed first-chunk layout was not applied; rebuild and deploy "
                               "gather CPU service, Host and kernel")


def percentile(values: Sequence[float], fraction: float) -> float:
    if not values or not 0 <= fraction <= 1:
        raise ValueError("percentile requires samples and a fraction in [0, 1]")
    ordered = sorted(values)
    position = fraction * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def summarize_profiles(
    samples: Sequence[Mapping[str, object]], cores: int, requests: int, coalesce_sges: bool,
) -> tuple[dict[str, float], list[dict[str, float]]]:
    """Validate each lane's final window and keep parallel lanes separate."""
    if not samples or not 1 <= cores <= 8 or requests < 0:
        raise ValueError("profile summary requires samples, 1..8 cores and a request count")
    host_values = {field: [] for field in HOST_FIELDS}
    core_values = [
        {field: [] for field in ("requests", "window_count", *COUNTERS, *(s[0] for s in STAGE_BOUNDARIES))}
        for _ in range(cores)
    ]
    lane_capacity = (GATHER_WINDOW_ROWS + cores - 1) // cores
    last_sequence = -1
    for snapshot in samples:
        sequence = int(snapshot["sequence"])
        if sequence <= last_sequence:
            raise ValueError("profile sequence must increase for each measured call")
        last_sequence = sequence
        host = snapshot["host"]
        lanes = snapshot["cores"]
        if not isinstance(host, Mapping) or not isinstance(lanes, Sequence) or len(lanes) != cores:
            raise ValueError("profile host or core count does not match this benchmark")
        for field in HOST_FIELDS:
            value = int(host[field])
            if value < 0:
                raise ValueError("negative host profile duration")
            host_values[field].append(value)
        seen = set()
        for lane in lanes:
            core = int(lane["core"])
            if core not in range(cores) or core in seen:
                raise ValueError("duplicate or invalid core in profile")
            seen.add(core)
            if int(lane["sequence"]) != sequence or int(lane.get("result", 0)) != 0:
                raise ValueError("profile has a stale sequence or failed lane")
            lane_requests = requests * (core + 1) // cores - requests * core // cores
            capacity = lane_capacity
            if coalesce_sges and lane_requests > capacity:
                capacity -= capacity % GATHER_SGL_SIZE
            windows = max(1, (lane_requests + capacity - 1) // capacity)
            final_requests = lane_requests - (windows - 1) * capacity
            if int(lane.get("window_count", 1)) != windows or int(lane["requests"]) != final_requests:
                raise ValueError(f"core {core} profile does not match its final window")
            values = core_values[core]
            values["requests"].append(final_requests)
            values["window_count"].append(windows)
            for name, duration in profile_stage_cycles(lane).items():
                values[name].append(duration)
            for field in COUNTERS:
                value = int(lane.get(field, 0))
                if value < 0:
                    raise ValueError("negative core profile counter")
                values[field].append(value)
    return (
        {field: statistics.mean(values) for field, values in host_values.items()},
        [{field: statistics.mean(values) for field, values in lane.items()} for lane in core_values],
    )


def print_profiles(samples: list[dict[str, object]], cores: int, request_count: int, coalesce_sges: bool) -> None:
    host, lanes = summarize_profiles(samples, cores, request_count, coalesce_sges)
    print(
        f"GATHER_PROFILE_CONFIG profile=on cpu_profile=external samples={len(samples)} "
        f"first_sequence={samples[0]['sequence']} last_sequence={samples[-1]['sequence']} "
        f"clock_mhz={PROFILE_CLOCK_MHZ if PROFILE_CLOCK_MHZ is not None else 'unverified'} "
        "kernel_scope=last_window_per_lane overhead_included=1 snapshot_copy_outside_call=1",
        flush=True,
    )
    print("GATHER_PROFILE_HOST " + " ".join(
        f"{field.removesuffix('_ns')}_us={value / 1000:.3f}" for field, value in host.items()
    ))
    for core, lane in enumerate(lanes):
        fields = [f"core={core}", f"requests={lane['requests']:.0f}", f"window_count={lane['window_count']:.0f}"]
        fields += [f"{name}_cycles={lane[name]:.1f}" for name, _, _ in STAGE_BOUNDARIES]
        fields += [f"{field}={lane[field]:.1f}" for field in COUNTERS]
        if PROFILE_CLOCK_MHZ is not None:
            fields += [f"{name}_us={lane[name] / PROFILE_CLOCK_MHZ:.3f}"
                       for name, _, _ in STAGE_BOUNDARIES]
        print("GATHER_PROFILE_CORE " + " ".join(fields))


def latency_summary(samples_us: Sequence[float], payload_bytes: int) -> dict[str, float]:
    mean_us = statistics.mean(samples_us)
    p50_us = percentile(samples_us, 0.50)
    return {
        "mean_us": mean_us, "p50_us": p50_us,
        "p95_us": percentile(samples_us, 0.95), "p99_us": percentile(samples_us, 0.99),
        "useful_GiBps": payload_bytes / (p50_us / 1e6) / 1024**3,
    }


def csv_metadata(cores: int, device_id: int, kernel: str, put_kernel: str,
                 graph: bool, profile_samples: int, request_count: int = REQUEST_COUNT,
                 warmup: int = WARMUP, iterations: int = ITERATIONS) -> dict[str, object]:
    now = datetime.now(timezone.utc)
    local = now.astimezone(timezone(timedelta(hours=8)))
    revision, dirty = "", "unknown"
    try:
        repo = Path(__file__).resolve().parents[2]
        revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, check=True,
                                  capture_output=True, text=True).stdout.strip()
        status = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                                cwd=repo, check=True, capture_output=True, text=True).stdout
        dirty = int(bool(status.strip()))
    except (OSError, subprocess.CalledProcessError):
        pass  # A deployed source bundle need not contain .git.
    return {
        "schema_version": 11,
        "run_id": now.strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8],
        "started_at_utc": now.isoformat(), "run_label": RUN_LABEL,
        "started_at_local": local.isoformat(), "timezone": "Asia/Shanghai",
        "run_directory": (local.strftime("%Y%m%d_%H%M%S") +
                          f"-cores{cores}-token-bytes{TOKEN_BYTES}-request-count{request_count}"),
        "git_revision": revision, "git_dirty": dirty,
        "mode": "gather_read", "device_id": device_id, "cores": cores,
        "token_bytes": TOKEN_BYTES, "request_count": request_count,
        "payload_bytes": request_count * TOKEN_BYTES, "table_capacity": TABLE_CAPACITY,
        "tokens_per_block": TOKENS_PER_BLOCK, "sgl": GATHER_SGL_SIZE, "seed": SEED,
        "output_layout": os.environ.get("KVAF_GATHER_OUTPUT_LAYOUT", "random"),
        "coalesce_sges": int(os.environ.get("KVAF_AIV_GATHER_COALESCE_SGES", "0") or "0"),
        "configured_chunk_bytes": configured_chunk_bytes(),
        "configured_prepare_ahead": configured_prepare_ahead(),
        "configured_cooperative_chunks": configured_cooperative_chunks(),
        "configured_first_chunk_divisor": configured_first_chunk_divisor(),
        "trusted_gather_inputs": int(os.environ.get("KVAF_GATHER_TRUSTED_INPUTS", "1") or "1"),
        "warmup": warmup, "iterations": iterations, "profile_samples": profile_samples,
        "kernel_profile_scope": "last_window_per_lane" if profile_samples else "off",
        "clock_mhz": PROFILE_CLOCK_MHZ if PROFILE_CLOCK_MHZ is not None else "",
        "clock_source": "configured" if PROFILE_CLOCK_MHZ is not None else "unverified",
        "cpu_profile": "external", "kernel_path": kernel, "put_kernel_path": put_kernel,
        "cpu_service_addr": os.environ.get("KVAF_CPU_SERVICE_ADDR", ""),
        "request_plan": "fixed_random", "execution": "graph" if graph else "eager",
        "timing_contract": "graph_replay_to_device_completion" if graph else "async_call_to_device_completion",
    }


def export_csv_results(
    directory: str | Path, metadata: Mapping[str, object], samples_us: Sequence[float],
    snapshots: Sequence[Mapping[str, object]], profile_calls_us: Sequence[float],
    error: BaseException | None = None,
) -> list[Path]:
    """Write only outside measured loops; preserve completed samples on failure.

    All four files share run_id/config columns. Host and AIV rows are separate
    so multi-core rows cannot accidentally multiply the Host time in a sum.
    """
    if len(snapshots) != len(profile_calls_us):
        raise ValueError("profile snapshots and synchronous call samples must match")
    cores, requests = int(metadata["cores"]), int(metadata["request_count"])
    coalesce_sges = bool(int(metadata.get("coalesce_sges", 0)))
    host_mean, core_means = summarize_profiles(snapshots, cores, requests, coalesce_sges) if snapshots else ({}, [])
    clock = metadata["clock_mhz"]
    stages = [name for name, _, _ in STAGE_BOUNDARIES]
    host_columns = [field.removesuffix("_ns") + "_us" for field in HOST_FIELDS]
    timed_counters = [field for field in COUNTERS if field.endswith("_cycles")]
    core_columns = ["requests", "window_count", *(name + "_cycles" for name in stages),
                    *(name + "_us" for name in stages), *COUNTERS,
                    *(field.removesuffix("_cycles") + "_us" for field in timed_counters)]

    def core_fields(lane: Mapping[str, object], mean: bool = False) -> dict[str, object]:
        row = {"requests": lane["requests"], "window_count": lane.get("window_count", 1),
               **{key: lane.get(key, 0) for key in COUNTERS}}
        durations = None if mean else profile_stage_cycles(lane)
        for name, begin, end in STAGE_BOUNDARIES:
            cycles = lane[name] if mean else durations[name]
            row[name + "_cycles"] = cycles
            row[name + "_us"] = cycles / float(clock) if clock != "" else ""
        for field in timed_counters:
            row[field.removesuffix("_cycles") + "_us"] = float(row[field]) / float(clock) if clock != "" else ""
        return row

    def host_fields(host: Mapping[str, object]) -> dict[str, object]:
        return {field.removesuffix("_ns") + "_us": float(host[field]) / 1000 for field in HOST_FIELDS}

    summary = []
    if error is not None:
        summary.append({"row_kind": "error", "error_type": type(error).__name__, "error_message": str(error)})
    e2e_rows = []
    if samples_us:
        summary.append({"row_kind": "e2e_summary", "profile": "off", "samples": len(samples_us),
                        **latency_summary(samples_us, int(metadata["payload_bytes"]))})
        e2e_rows = [{"sample_index": index, "profile": "off", "e2e_us": elapsed,
                     "useful_GiBps": int(metadata["payload_bytes"]) / (elapsed / 1e6) / 1024**3}
                    for index, elapsed in enumerate(samples_us, 1)]
    host_rows, core_rows = [], []
    if snapshots:
        sequence_range = {"first_sequence": snapshots[0]["sequence"],
                          "last_sequence": snapshots[-1]["sequence"]}
        summary.append({"row_kind": "profile_e2e_summary", "profile": "on", "samples": len(snapshots),
                        **sequence_range, **latency_summary(profile_calls_us, int(metadata["payload_bytes"]))})
        summary.append({"row_kind": "profile_host_mean", "profile": "on", "samples": len(snapshots),
                        **sequence_range, **host_fields(host_mean)})
        for core, lane in enumerate(core_means):
            summary.append({"row_kind": "profile_core_mean", "profile": "on", "core": core,
                            "samples": len(snapshots), **sequence_range, **core_fields(lane, mean=True)})
        for index, (snapshot, elapsed) in enumerate(zip(snapshots, profile_calls_us), 1):
            key = {"sample_index": index, "profile": "on", "sequence": snapshot["sequence"]}
            host_rows.append({**key, "call_e2e_us": elapsed, **host_fields(snapshot["host"])})
            for lane in snapshot["cores"]:
                core_rows.append({**key, "core": lane["core"], **core_fields(lane)})
    output_root = Path(directory).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    # Atomically reserve a directory for this test, including same-second runs.
    # The readable name carries the test configuration; CSV run_id remains the
    # unique join key. Never mix or overwrite files from an earlier test.
    suffix = 1
    while True:
        folder = str(metadata["run_directory"])
        target = output_root / (folder if suffix == 1 else f"{folder}_{suffix}")
        try:
            target.mkdir()
            break
        except FileExistsError:
            suffix += 1
    metadata = {**metadata, "run_directory": target.name}
    # Keep less frequently compared transport/timing metadata before mode,
    # leaving the shape and measurements together on the right. Refer to field
    # names here: spreadsheet letters change whenever the schema is reordered.
    before_mode = ("clock_mhz", "clock_source", "cpu_profile", "kernel_path", "put_kernel_path",
                   "request_plan", "timing_contract")
    metadata_columns = [key for key in metadata if key not in before_mode]
    mode_index = metadata_columns.index("mode")
    metadata_columns[mode_index:mode_index] = before_mode
    stage_cycle_columns = [name + "_cycles" for name in stages]
    stage_time_columns = [name + "_us" for name in stages if name != "total"]
    summary_core_columns = [field for field in core_columns
                            if field not in (*stage_cycle_columns, *stage_time_columns, "total_us")]
    outputs = (
        ("summary", ["row_kind", "profile",
                     "samples", "first_sequence", "last_sequence", "mean_us", "p50_us", "p95_us", "p99_us", "useful_GiBps",
                     *host_columns, *stage_time_columns, *stage_cycle_columns, "core",
                     "error_type", "error_message", *summary_core_columns], summary),
        ("e2e", ["sample_index", "profile", "e2e_us", "useful_GiBps"], e2e_rows),
        ("profile_host", ["sample_index", "profile", "sequence", "call_e2e_us", *host_columns], host_rows),
        ("profile_core", ["sample_index", "profile", "sequence", "core", *core_columns], core_rows),
    )
    paths = []
    for name, columns, rows in outputs:
        path = target / f"{name}.csv"
        # A new per-test directory plus exclusive creation protect measurements.
        with path.open("x", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=[*metadata_columns, *dict.fromkeys(columns)])
            writer.writeheader()
            writer.writerows({**metadata, **row,
                              "timing_contract": "synchronous_call_with_status_check"
                              if row.get("profile") == "on" else metadata["timing_contract"]}
                             for row in rows)
        paths.append(path)
    return paths


def token_pattern(torch, token_ids, token_bytes: int):
    """Deterministic bytes depend on the source token as well as its byte offset."""
    x = token_ids.to(torch.int64).unsqueeze(1)
    y = torch.arange(token_bytes, dtype=torch.int64, device=token_ids.device).unsqueeze(0)
    return ((x * 37 + y * 13 + (y >> 3) + (x >> 8) * (y % 7)) % 251).to(torch.uint8)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--acl-graph", action="store_true",
                        help="capture one Gather READ and time device completion after each replay")
    parser.add_argument("--multi-graph-check", action="store_true",
                        help="check two resident Gather graphs and eager before single-node graph timing")
    parser.add_argument("--request-count", type=int, default=REQUEST_COUNT)
    parser.add_argument("--warmup", type=int, default=WARMUP)
    parser.add_argument("--iterations", type=int, default=ITERATIONS)
    args = parser.parse_args(argv)
    if args.multi_graph_check and not args.acl_graph:
        parser.error("--multi-graph-check requires --acl-graph")
    profile_samples = 0 if args.acl_graph else PROFILE_SAMPLES
    if os.environ.get("KVAF_RUN_NPU_TESTS") != "1":
        print("SKIP: set KVAF_RUN_NPU_TESTS=1 on the A5/CANN target")
        return 77
    if os.environ.get("KVAF_AIV_GATHER_PROBE"):
        print("FAIL: gather prefix probes cannot collect performance; use KVAF_AIV_GATHER_PROBE with test_aiv_gather_batch_get.py",
              file=sys.stderr)
        return 2
    if os.environ.get("KVAF_AIV_GATHER_CHECK_STATUS") == "1":
        print("FAIL: unset KVAF_AIV_GATHER_CHECK_STATUS for the asynchronous performance baseline",
              file=sys.stderr)
        return 2
    try:
        cores = int(os.environ.get("KVAF_NPU_CORE_COUNT", "1"))
        validate_config(cores, args.request_count, args.warmup, args.iterations, profile_samples)
        kernel, put_kernel = kernel_paths("gather_read")
        endpoint = os.environ.get("KVAF_CPU_SERVICE_ADDR")
        if not endpoint:
            raise ValueError("KVAF_CPU_SERVICE_ADDR is not set")
    except ValueError as error:
        print(f"FAIL: {error}", file=sys.stderr)
        return 2

    from utils.backend import detect_torch_backend
    from utils.npu_eids import parse_npu_eids
    import kvaf

    backend = detect_torch_backend()
    if backend.name != "npu" or not hasattr(kvaf, "NpuRuntime"):
        raise RuntimeError("hardware benchmark was requested but NPU Runtime is unavailable")
    coalesce = os.environ.get("KVAF_AIV_GATHER_COALESCE_SGES") == "1"
    check_schedule = coalesce or configured_first_chunk_divisor()
    if (profile_samples or check_schedule) and not all(
        hasattr(kvaf.NpuRuntime, method) for method in (
        "start_gather_batch_get_profile", "gather_batch_get_profile", "stop_gather_batch_get_profile",
    )):
        raise RuntimeError("rebuild KVAF Host/Python and gather kernel for gather profiling")
    torch = backend.torch
    device_id = int(os.environ.get("DEVICE_ID", "0"))
    torch.npu.set_device(device_id)
    device = f"npu:{device_id}"
    block_bytes = TOKEN_BYTES * TOKENS_PER_BLOCK
    payload_bytes = args.request_count * TOKEN_BYTES
    put = kvaf.PutExecutionConfig("urma", "aiv")
    get = kvaf.GetExecutionConfig("urma", "aiv", "gather")
    runtime = kvaf.NpuRuntime(
        TOKEN_BYTES, TOKENS_PER_BLOCK, device_id=device_id, default_put=put, default_get=get,
        npu_eids=parse_npu_eids(os.environ.get("KVAF_NPU_EIDS")),
        put_resources=[(put, kvaf.ExecutionResources(cores=cores, jettys=2, kernel_path=put_kernel))],
        get_resources=[(get, kvaf.ExecutionResources(
            cores=cores, kernel_path=kernel, gather_sgl_size=GATHER_SGL_SIZE,
            trusted_get_inputs=(os.environ.get("KVAF_GATHER_TRUSTED_INPUTS", "1") or "1") == "1"))],
    )
    metadata = csv_metadata(cores, device_id, kernel, put_kernel, args.acl_graph, profile_samples,
                            args.request_count, args.warmup, args.iterations)
    layout = metadata["output_layout"]
    samples_us, snapshots, profile_calls_us = [], [], []
    graph = stream = None
    graph_lease = 0
    try:
        runtime.link_to(endpoint)
        print(
            f"GATHER_PERF_CONFIG mode=gather_read execution={metadata['execution']} "
            f"cores={cores} token_bytes={TOKEN_BYTES} "
            f"requests={args.request_count} payload_bytes={payload_bytes} table_capacity={TABLE_CAPACITY} "
            f"tokens_per_block={TOKENS_PER_BLOCK} sgl={GATHER_SGL_SIZE} seed={SEED} output_layout={layout} "
            f"populate_chunk_entries={POPULATE_CHUNK_ENTRIES} "
            f"coalesce_sges={metadata['coalesce_sges']} "
            f"configured_chunk_bytes={metadata['configured_chunk_bytes']} "
            f"configured_first_chunk_divisor={metadata['configured_first_chunk_divisor']} "
            f"warmup={args.warmup} iterations={args.iterations} profile_samples={profile_samples} "
            f"plan=fixed_random timing={metadata['timing_contract']}",
            flush=True,
        )
        print("GATHER_PERF_PHASE_BEGIN phase=initialize", flush=True)
        phase_start = time.perf_counter()
        runtime.initialize(TABLE_CAPACITY * block_bytes, block_bytes)
        print(f"GATHER_PERF_PHASE_DONE phase=initialize "
              f"elapsed_ms={(time.perf_counter() - phase_start) * 1000:.3f}", flush=True)

        print("GATHER_PERF_PHASE_BEGIN phase=populate_table", flush=True)
        phase_start = time.perf_counter()
        populate_entries = min(POPULATE_CHUNK_ENTRIES, TABLE_CAPACITY)
        # Keep one registered HBM source across all puts, including a short tail.
        # Global token IDs preserve source-address checks; generate on NPU to
        # avoid rebuilding and uploading the entire DDR payload through the CPU.
        source = torch.empty((populate_entries, block_bytes), dtype=torch.uint8, device=device)
        token_ids = torch.arange(populate_entries * TOKENS_PER_BLOCK, dtype=torch.int64, device=device)
        populate_offsets = [i * block_bytes for i in range(populate_entries)]
        populate_lengths = [block_bytes] * populate_entries
        # Single pool row/layer: the DSA key is the block ordinal.
        prepare_keys = torch.arange(TABLE_CAPACITY, dtype=torch.int64, device="cpu")
        for start in range(0, TABLE_CAPACITY, populate_entries):
            count = min(populate_entries, TABLE_CAPACITY - start)
            ids = token_ids[:count * TOKENS_PER_BLOCK] + start * TOKENS_PER_BLOCK
            source[:count].copy_(token_pattern(torch, ids, TOKEN_BYTES).reshape(count, block_bytes))
            runtime.batch_put(
                prepare_keys[start:start + count], source,
                populate_offsets[:count], populate_lengths[:count],
            )
        torch.npu.synchronize()
        print(f"GATHER_PERF_PHASE_DONE phase=populate_table entries={TABLE_CAPACITY} "
              f"elapsed_ms={(time.perf_counter() - phase_start) * 1000:.3f}", flush=True)

        print("GATHER_PERF_PHASE_BEGIN phase=prepare_access_table", flush=True)
        phase_start = time.perf_counter()
        table = runtime.prepare_access_table(prepare_keys)
        view = runtime.access_table_view(table, device="npu", capacity=TABLE_CAPACITY)
        torch.npu.synchronize()
        print(f"GATHER_PERF_PHASE_DONE phase=prepare_access_table "
              f"elapsed_ms={(time.perf_counter() - phase_start) * 1000:.3f}", flush=True)
        generator = torch.Generator().manual_seed(SEED)
        indices_cpu = torch.randint(TABLE_CAPACITY, (args.request_count,), generator=generator, dtype=torch.int32)
        slots_cpu = torch.randint(TOKENS_PER_BLOCK, (args.request_count,), generator=generator, dtype=torch.int32)
        rows_cpu = torch.tensor(make_output_rows(
            args.request_count, cores, GATHER_SGL_SIZE, layout,
            lambda count: torch.randperm(count, generator=generator).tolist()), dtype=torch.int32)
        indices = indices_cpu.to(device)
        offsets = (slots_cpu * TOKEN_BYTES).to(device)
        rows = rows_cpu.to(device)
        miss_count = torch.tensor([args.request_count], dtype=torch.int32, device=device)
        output = torch.full((args.request_count + 2, TOKEN_BYTES), 0xAD, dtype=torch.uint8, device=device)
        torch.npu.synchronize()

        def batch_get(*, checked: bool = False) -> None:
            runtime.batch_get(view, indices, offsets, miss_count, rows, output, synchronize=checked)
            if not checked:
                # Same timing contract as the direct benchmark: asynchronous
                # submission followed by caller-owned completion, without D2H.
                torch.npu.synchronize()

        # Check all payload bytes and the two untouched guard rows outside timing.
        if check_schedule:
            runtime.start_gather_batch_get_profile()
        batch_get(checked=True)
        if check_schedule:
            preflight_profile = runtime.gather_batch_get_profile()
            runtime.stop_gather_batch_get_profile()
            if coalesce:
                check_coalesced_profile(preflight_profile)
            check_progress_profile(preflight_profile)
        expected = torch.full((args.request_count + 2, TOKEN_BYTES), 0xAD, dtype=torch.uint8)
        source_ids = indices_cpu.to(torch.int64) * TOKENS_PER_BLOCK + slots_cpu
        for start in range(0, args.request_count, 128):
            end = min(start + 128, args.request_count)
            expected[rows_cpu[start:end].long()] = token_pattern(torch, source_ids[start:end], TOKEN_BYTES)
        if not torch.equal(output.cpu(), expected):
            raise AssertionError("gather correctness preflight payload/guard mismatch")

        measure = batch_get
        check_replay = None
        if args.acl_graph:
            stream = torch.npu.current_stream()
            execution = kvaf.GetExecutionConfig("urma", "aiv", "gather")
            if args.multi_graph_check:
                # Partial requests can shift lane boundaries. Contiguous
                # output keeps every coalesced SGE valid across those cuts.
                graph_rows_cpu = (torch.arange(1, args.request_count + 1, dtype=torch.int32)
                                  if coalesce else rows_cpu)
                graph_rows = graph_rows_cpu.to(device) if coalesce else rows

                def verify_graph_output(result, active):
                    wanted = torch.full_like(expected, 0xAD)
                    wanted[graph_rows_cpu[:active].long()] = expected[rows_cpu[:active].long()]
                    if not torch.equal(result.cpu(), wanted):
                        raise AssertionError("Gather multi-graph payload/guard mismatch")

                validate_aiv_gather_scatter_graphs(
                    runtime, torch, kvaf, execution, stream, view, (indices, offsets, graph_rows),
                    output, args.request_count, verify_graph_output, guard=0xAD)
            graph_lease = runtime.begin_get_graph(execution, output, args.request_count, stream)
            graph = kvaf.AclGraph()
            graph.capture_begin(stream)
            runtime.batch_get(view, indices, offsets, miss_count, rows, output, stream=stream,
                              synchronize=False, execution=execution, graph_lease=graph_lease)
            graph.capture_end()

            def measure():
                graph.replay()
                torch.npu.synchronize()

            def check_replay():
                runtime.check_batch_get_status(stream, execution=execution, graph_lease=graph_lease)

            # Cross the window boundary in both directions with the same graph
            # and buffers. Restore the full count before performance sampling.
            counts = (args.request_count,) * 2 if args.request_count <= GATHER_WINDOW_ROWS else (
                args.request_count, 0, GATHER_WINDOW_ROWS, args.request_count)
            for active in counts:
                miss_count.fill_(active)
                output.fill_(0xAD)
                torch.npu.synchronize()
                measure()
                check_replay()
                actual = output.cpu()
                if active == args.request_count:
                    correct = torch.equal(actual, expected)
                else:
                    active_rows = rows_cpu[:active].long()
                    correct = torch.equal(actual[active_rows], expected[active_rows])
                    actual[active_rows] = 0xAD
                    correct = correct and bool((actual == 0xAD).all())
                if not correct:
                    raise AssertionError(f"Gather graph replay with {active} requests has a payload/guard mismatch")
        print("GATHER_PERF_CORRECTNESS_PASS", flush=True)

        for _ in range(args.warmup):
            measure()
            if check_replay:
                check_replay()
        for _ in range(args.iterations):
            begin = time.perf_counter_ns()
            measure()
            samples_us.append((time.perf_counter_ns() - begin) / 1000)
            if check_replay:
                check_replay()
        if samples_us:
            result = latency_summary(samples_us, payload_bytes)
            print(
                f"GATHER_PERF_RESULT execution={metadata['execution']} timing={metadata['timing_contract']} "
                f"profile=off cpu_profile=external samples={args.iterations} warmup_excluded={args.warmup} "
                f"mean_us={result['mean_us']:.3f} p50_us={result['p50_us']:.3f} "
                f"p95_us={result['p95_us']:.3f} p99_us={result['p99_us']:.3f} "
                f"useful_GiBps={result['useful_GiBps']:.3f} bandwidth_basis=p50_us",
                flush=True,
            )
        else:
            print("GATHER_PERF_SKIPPED profile=off reason=iterations_zero", flush=True)
        if profile_samples:
            print(f"GATHER_PROFILE_PHASE_BEGIN warmup=1 samples={profile_samples}", flush=True)
            runtime.start_gather_batch_get_profile()
            batch_get(checked=True)  # Warm the profiling path; exclude this sample.
            for _ in range(profile_samples):
                begin = time.perf_counter_ns()
                batch_get(checked=True)
                elapsed = (time.perf_counter_ns() - begin) / 1000
                snapshots.append(dict(runtime.gather_batch_get_profile()))
                profile_calls_us.append(elapsed)
            runtime.stop_gather_batch_get_profile()
            print_profiles(snapshots, cores, args.request_count, coalesce)
        return 0
    finally:
        # CSV I/O is outside both timed groups. Preserve successful baseline or
        # profile samples even when a later sample fails; retain the original
        # device exception if export or shutdown fails as well.
        original = sys.exc_info()[1]
        try:
            paths = export_csv_results(CSV_OUTPUT_DIR, metadata, samples_us, snapshots,
                                       profile_calls_us, original)
            for path in paths:
                print(f"GATHER_CSV_FILE path={path}", flush=True)
        except Exception as export_error:
            if original is None:
                raise
            print(f"GATHER_CSV_ERROR preserving original exception: {export_error}", file=sys.stderr)
        finally:
            # Keep all request/output tensors alive through transport shutdown.
            try:
                try:
                    if graph is not None and graph.capturing:
                        graph.capture_end()
                finally:
                    if graph is not None and graph.ready:
                        graph.synchronize()
                        graph.reset()
                    if graph_lease:
                        runtime.end_get_graph(graph_lease, stream, discard_result=original is not None)
            except Exception as error:
                if original is None:
                    raise
                print(f"GATHER_GRAPH_TEARDOWN_ERROR preserving original exception: {error}", file=sys.stderr)
            finally:
                shutdown_runtime(runtime)


if __name__ == "__main__":
    raise SystemExit(main())
