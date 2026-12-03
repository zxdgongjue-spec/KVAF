#!/usr/bin/env python3
"""Join CPU and NPU Gather samples by wire identity, without aligning clocks."""

import argparse
import csv
import json
from pathlib import Path
import re
import sys

CPU_ROW = re.compile(r"\bCPU_GATHER_PROFILE\s+(.*)")
CPU_THREAD = re.compile(r"\bCPU_GATHER_THREAD_PROFILE\s+(.*)")
KEY_FIELDS = ("epoch", "region", "session", "control_address", "lane", "sequence")
CPU_DURATIONS = ("total_ns", "prepare_ns", "copy_ns", "ack_ns", "dispatch_to_copy_ns", "join_wait_ns",
                 "source_copy_max_ns", "address_wait_max_ns", "group_wait_max_ns")


def paths(inputs, pattern):
    result = set()
    for value in inputs:
        path = Path(value).expanduser()
        if path.is_dir():
            result.update(item.resolve() for item in path.rglob(pattern))
        elif path.is_file():
            result.add(path.resolve())
        else:
            raise ValueError(f"input does not exist: {path}")
    if not result:
        raise ValueError(f"no {pattern} inputs found")
    return sorted(result)


def identity(values):
    try:
        return tuple(int(values[field]) for field in KEY_FIELDS)
    except (KeyError, ValueError) as error:
        raise ValueError("missing/invalid Gather identity; use matching rebuilt CPU/NPU binaries") from error


def cpu_samples(inputs):
    records, threads = {}, {}
    for path in inputs:
        for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
            match = CPU_ROW.search(line) or CPU_THREAD.search(line)
            if not match:
                continue
            values = dict(re.findall(r"(\w+)=([^\s]+)", match.group(1)))
            key = identity(values)
            source = f"{path}:{number}"
            values["log_source"] = source
            if CPU_ROW.search(line):
                if key in records:
                    raise ValueError(f"duplicate CPU identity {key}: {records[key]['log_source']} and {source}")
                records[key] = values
            else:
                worker = int(values["worker"])
                lane_threads = threads.setdefault(key, {})
                if worker in lane_threads:
                    raise ValueError(f"duplicate CPU thread identity {key}, worker={worker}: {source}")
                lane_threads[worker] = values
    return records, threads


def join(cpu_files, npu_files):
    cpu, threads = cpu_samples(cpu_files)
    rows, samples, missing, invalid = [], [], [], []
    seen = set()
    overwritten = 0
    total = 0
    for path in npu_files:
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("backend") != "gather_read":
            continue
        if "linked_samples" not in record:
            raise ValueError(f"{path}: no linked Gather samples; rerun with the correlation build")
        overwritten += int(record.get("linked_sampling", {}).get("unretained_timed_samples", 0))
        for sample in record["linked_samples"]:
            total += 1
            link = sample["gather_link"]
            if (link["first_sequence"] != sample["sequence"] or link["last_sequence"] != sample["sequence"] or
                    link["windows"] != 1 or link["launch_sequence"] != sample["launch_sequence"]):
                raise ValueError(f"{path}: NPU record does not identify one wire window")
            key = identity(dict(sample["gather_link"], sequence=sample["sequence"]))
            if key in seen:
                raise ValueError(f"duplicate NPU identity {key}: {path}")
            seen.add(key)
            context = dict(phase=path.parent.name, device=record["device"],
                           replay=sample["replay"], graph_node=sample["graph_node"],
                           **dict(zip(KEY_FIELDS, key)), window_base=sample["window_base"])
            if key not in cpu:
                missing.append(dict(context, npu_source=str(path)))
                continue
            request = cpu[key]
            stages = sample["stages"]
            lane_threads = list(threads.get(key, {}).values())
            if (request.get("result") != "ok" or int(request["rows"]) != int(stages["spans"]) or
                    int(request["bytes"]) != int(stages["bytes"]) or
                    len(lane_threads) != int(request["active_threads"]) or
                    any(not 0 <= int(thread["worker"]) < len(lane_threads) for thread in lane_threads) or
                    any(field not in request or int(request[field]) < 0 for field in CPU_DURATIONS)):
                invalid.append(dict(context, cpu_source=request["log_source"],
                                    reason="CPU failure, payload mismatch or incomplete timing/thread samples"))
                continue
            row = dict(context, rows=int(request["rows"]), bytes=int(request["bytes"]),
                       cpu_threads=len(lane_threads))
            row.update({"cpu_" + field: int(request[field]) for field in CPU_DURATIONS if field in request})
            row.update({"npu_" + name[:-3] + "_ns": round(float(value) * 1000)
                        for name, value in stages.items() if name.endswith("_us")})
            rows.append(row)
            samples.append(dict(context, cpu=request, cpu_threads=lane_threads, npu=sample,
                                npu_source=str(path)))
    coverage = dict(npu_samples=total, matched=len(rows), missing_cpu=len(missing), invalid=len(invalid),
                    unretained_timed_npu_samples=overwritten, clocks_aligned=False,
                    missing=missing, invalid_samples=invalid)
    return rows, dict(coverage=coverage, samples=samples)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", nargs="+", required=True, help="CPU service logs or directories")
    parser.add_argument("--npu", nargs="+", required=True, help="NPU *.profile.json files or result directories")
    parser.add_argument("--output", type=Path, required=True, help="new output directory")
    args = parser.parse_args(argv)
    try:
        cpu_files, npu_files = paths(args.cpu, "*.log"), paths(args.npu, "*.profile.json")
        rows, report = join(cpu_files, npu_files)
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output / "joined.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        fields = list(dict.fromkeys(field for row in rows for field in row)) or list(KEY_FIELDS)
        with (args.output / "joined.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        coverage = report["coverage"]
        print(f"GATHER_PROFILE_JOIN matched={coverage['matched']} missing_cpu={coverage['missing_cpu']} "
              f"invalid={coverage['invalid']} unretained_timed_npu_samples="
              f"{coverage['unretained_timed_npu_samples']} output={args.output}")
        if not rows or coverage["missing_cpu"] or coverage["invalid"]:
            print("incomplete correlation; inspect joined.json coverage and CPU profile buffer logs", file=sys.stderr)
            return 2
    except (ValueError, KeyError, TypeError, OSError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
