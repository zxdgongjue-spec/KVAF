#!/usr/bin/env python3
"""Compare isolated and concurrent sustained BatchGet bandwidth."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from utils.get_options import (
    AIV_SEQUENTIAL_BACKENDS, add_backend_arguments, add_kernel_profile_arguments, add_workload_arguments,
    configure_backend_help, gather_read_wave_settings, parallelism_field, parse_core_fe_map,
    resolve_backend, validate_parallelism, validate_workload, workload_command,
)
from utils.npu_eids import parse_npu_eids
from utils.perf_execution import add_execution_metadata


def parse_device_peer(value):
    device, separator, peer = value.partition("=")
    try:
        device = int(device)
    except ValueError:
        device = -1
    host, colon, port = peer.rpartition(":")
    if (not separator or device < 0 or not host or not colon or not port.isascii()
            or not port.isdecimal() or not 1 <= int(port) <= 65535
            or any(character.isspace() for character in peer)):
        raise argparse.ArgumentTypeError("expected DEVICE=HOST:PORT with a nonnegative device ID and port 1..65535")
    return device, peer


def resolve_device_peers(args, parser):
    overrides = {}
    for device, peer in args.device_peer:
        if device not in args.devices:
            parser.error(f"--device-peer device {device} is not in --devices")
        if device in overrides:
            parser.error(f"--device-peer specified more than once for device {device}")
        overrides[device] = peer
    args.device_peers = {str(device): overrides.get(device, args.peer) for device in args.devices}
    if any(not peer.strip() for peer in args.device_peers.values()):
        parser.error("each device requires a CPU service via --peer or --device-peer")


def peer_for_device(config, device):
    # JSON object keys are strings; old result directories only stored one peer.
    return config.get("device_peers", {}).get(str(device), config.get("peer", ""))


def device_overrides(values, devices, option, convert, parser):
    overrides = {}
    for value in values:
        device, separator, fields = value.partition("=")
        if not separator or not device.isascii() or not device.isdecimal() or int(device) not in devices:
            parser.error(f"{option} expects DEVICE=VALUE for a device in --devices")
        device = str(int(device))
        if device in overrides or not fields.strip():
            parser.error(f"{option} needs one nonempty value for device {device}")
        try:
            overrides[device] = convert(fields)
        except (argparse.ArgumentTypeError, ValueError) as error:
            parser.error(f"{option} device {device}: {error}")
    return overrides


def worker_options(args, device, count):
    key = str(device)
    worker = argparse.Namespace(**vars(args))
    worker.parallelism = args.device_aiv_cores.get(key, count)
    setattr(worker, parallelism_field(args.backend), worker.parallelism)
    worker.jettys_per_core = args.device_jettys_per_core.get(key, args.jettys_per_core)
    worker.npu_eids = args.device_npu_eids.get(key, args.npu_eids)
    worker.peer_ub_device = args.device_peer_ub_devices.get(key, args.peer_ub_device)
    worker.core_fe_map = args.device_core_fe_maps.get(key)
    return worker


def worker_error(device, process, log_path, phase):
    tail = "\n".join(log_path.read_text(errors="replace").splitlines()[-60:])
    return RuntimeError(
        f"device {device} {phase}, exit_status={process.returncode}; log={log_path}\n{tail}"
    )


def run_group(args, devices, directory):
    directory.mkdir()
    runner = Path(os.environ.get(
        "KVAF_BATCH_GET_PERF_RUNNER",
        str(Path(__file__).resolve().parents[1] / "run_remote_cpu_batch_get_perf.sh"),
    )).resolve()
    children = []
    logs = []
    try:
        for device in devices:
            peer = args.device_peers[str(device)]
            worker = worker_options(args, device, args.parallelism)
            log_path = directory / f"device_{device}.log"
            log = log_path.open("w")
            logs.append(log)
            env = dict(os.environ, DEVICE_ID=str(device),
                       KVAF_CPU_SERVICE_ADDR=peer, PYTHONUNBUFFERED="1")
            if args.backend in ("aiv", *AIV_SEQUENTIAL_BACKENDS) and worker.parallelism is None:
                # The controller uses KVAF_BATCH_GET_AIV_CORES for sweeps.
                env.pop("KVAF_BATCH_GET_PERF_AIV_CORES", None)
            env["KVAF_REMOTE_CPU_PERF_TIMEOUT"] = str(math.ceil(args.ready_timeout + args.seconds + 60))
            command = [
                str(runner), str(args.build_dir),
                *workload_command(worker),
                "--peer", peer,
                "--graph-api", "acl",
                "--contention-control-dir", str(directory),
                "--contention-result", str(directory / f"device_{device}.json"),
                "--contention-graph-calls", str(args.graph_calls),
            ]
            if args.kernel_profile:
                command.extend(["--kernel-profile", "--kernel-profile-clock-mhz", str(args.kernel_profile_clock_mhz)])
            print(f"MULTICARD_WORKER phase={directory.name} device={device} peer={peer} log={log_path}", flush=True)
            process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=True)
            children.append((device, process, log_path))

        deadline = time.monotonic() + args.ready_timeout
        while not all((directory / f"ready_{device}").exists() for device in devices):
            for device, process, log_path in children:
                if process.poll() is not None:
                    raise worker_error(device, process, log_path, "exited before ready")
            if time.monotonic() >= deadline:
                raise RuntimeError(f"timed out waiting for workers; see {directory}")
            time.sleep(0.05)
        start = time.monotonic() + 0.25
        temporary = directory / "start.tmp"
        temporary.write_text(json.dumps({"start": start, "stop": start + args.seconds}))
        temporary.replace(directory / "start.json")
        print(f"MULTICARD_MEASURE phase={directory.name} devices={devices} seconds={args.seconds}", flush=True)
        deadline = start + args.seconds + 60
        while any(process.poll() is None for _, process, _ in children):
            for device, process, log_path in children:
                if process.poll() not in (None, 0):
                    raise worker_error(device, process, log_path, "failed during measurement")
            if time.monotonic() >= deadline:
                raise RuntimeError(f"measurement timed out; see {directory}")
            time.sleep(0.05)
        for device, process, log_path in children:
            if process.returncode != 0:
                raise worker_error(device, process, log_path, "failed during measurement")
        results = [json.loads((directory / f"device_{device}.json").read_text()) for device in devices]
        for device, result in zip(devices, results):
            if result["device"] != device or not result["verified"] or result["end"] <= result["start"]:
                raise RuntimeError(f"invalid result for device {device}")
            if result.get("peer") != args.device_peers[str(device)]:
                raise RuntimeError(f"CPU service mismatch for device {device}; see {directory}")
        return results
    finally:
        # Let healthy workers leave their barrier/loop and release remote DDR.
        if any(process.poll() is None for _, process, _ in children):
            (directory / "abort").touch()
            deadline = time.monotonic() + 5
            while any(process.poll() is None for _, process, _ in children) and time.monotonic() < deadline:
                time.sleep(0.05)
            for _, process, _ in children:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGTERM)
            for _, process, _ in children:
                if process.poll() is None:
                    try:
                        process.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
        for log in logs:
            log.close()


def markdown_table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    lines += ["| " + " | ".join(str(value) for value in row) + " |" for row in rows]
    return "\n".join(lines)


def write_summary(directory, isolated, concurrent, config=None):
    config = config or {}
    device_peers = {str(result["device"]): peer_for_device(config, result["device"]) for result in isolated}
    per_device_resources = any(config.get(key) for key in
                               ("device_aiv_cores", "device_jettys_per_core", "device_peer_ub_devices"))
    rows = []
    print("device  isolated_GB/s  concurrent_GB/s  retained_%  drop_%  CPU_service")
    for solo, shared in zip(isolated, concurrent):
        ratio = shared["bandwidth_GBps"] / solo["bandwidth_GBps"]
        row = {
            "backend": config.get("backend", "ubmem" if config.get("transport") == "ubmem" else "aiv"),
            "execution_mode": config.get("execution_mode", "unified"),
            "device": solo["device"], "peer": device_peers[str(solo["device"])],
            "graphs": config.get("graphs", 1),
            "isolated_GBps": solo["bandwidth_GBps"],
            "concurrent_GBps": shared["bandwidth_GBps"],
            "retained_percent": ratio * 100, "drop_percent": (1 - ratio) * 100,
        }
        if per_device_resources:
            for name in ("aiv_cores", "jettys_per_core", "peer_ub_device"):
                if name in solo:
                    row[name] = solo[name]
        if config.get("kernel_profile"):
            for phase, result in (("isolated", solo), ("concurrent", shared)):
                profile = result["kernel_profile"]
                if not result["profiling_enabled"] or profile["samples"] != result["batches"]:
                    raise ValueError(f"incomplete {phase} kernel profile for device {result['device']}")
                for name in ("samples", "mean_us", "p50_us", "mean_GBps", "p50_GBps"):
                    row[f"{phase}_kernel_{name}"] = profile[name]
                if row["backend"] == "aiv":
                    row[f"{phase}_kernel_max_core_p50_GBps"] = profile["max_core_p50_GBps"]
        rows.append(row)
        print(f"{row['device']:6d}  {row['isolated_GBps']:13.3f}  {row['concurrent_GBps']:15.3f}"
              f"  {row['retained_percent']:10.2f}  {row['drop_percent']:6.2f}  {row['peer']}")
    span = max(r["end"] for r in concurrent) - min(r["start"] for r in concurrent)
    overlap = max(0.0, min(r["end"] for r in concurrent) - max(r["start"] for r in concurrent))
    aggregate = {
        "isolated_sum_GBps": sum(r["bandwidth_GBps"] for r in isolated),
        "concurrent_sum_GBps": sum(r["bandwidth_GBps"] for r in concurrent),
        "concurrent_wall_GBps": sum(r["payload_bytes"] for r in concurrent) / span / 1e9,
        "measurement_span_seconds": span,
        "concurrent_payload_bytes": sum(r["payload_bytes"] for r in concurrent),
        "overlap_seconds": overlap, "overlap_percent": overlap / span * 100,
        "start_skew_ms": (max(r["start"] for r in concurrent) - min(r["start"] for r in concurrent)) * 1000,
    }
    aggregate["retained_percent"] = aggregate["concurrent_wall_GBps"] / aggregate["isolated_sum_GBps"] * 100
    aggregate["drop_percent"] = 100 - aggregate["retained_percent"]
    aggregate["lost_GBps"] = aggregate["isolated_sum_GBps"] - aggregate["concurrent_wall_GBps"]
    print(f"{'SUM':>6}  {aggregate['isolated_sum_GBps']:13.3f}  {aggregate['concurrent_sum_GBps']:15.3f}"
          f"  {'-':>10}  {'-':>6}")
    metrics = [
        ("单卡独立带宽之和", "isolated_sum_GBps", "GB/s"),
        ("各卡并发带宽之和", "concurrent_sum_GBps", "GB/s"),
        ("并发总吞吐（实际窗口）", "concurrent_wall_GBps", "GB/s"),
        ("总带宽减少量", "lost_GBps", "GB/s"),
        ("总带宽保留比例", "retained_percent", "%"),
        ("总带宽下降比例", "drop_percent", "%"),
        ("实际测量窗口", "measurement_span_seconds", "s"),
        ("测量窗口共同覆盖时长", "overlap_seconds", "s"),
        ("测量窗口重叠率", "overlap_percent", "%"),
        ("起跑偏差", "start_skew_ms", "ms"),
    ]
    print("\naggregate_metric                         value  unit")
    for _, key, unit in metrics:
        print(f"{key:36s}  {aggregate[key]:10.3f}  {unit}")
    with (directory / "summary.csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (directory / "aggregate.json").write_text(json.dumps(aggregate, indent=2) + "\n")
    metadata = {key: config[key] for key in (
        "backend", "transport", "execution_mode", "aiv_cores", "aicpu_workers", "requests", "request_length", "miss_count", "token_bytes", "table_capacity", "tokens_per_block",
        "seconds", "graphs", "graph_calls", "graph_api", "graph_replays", "warmup", "seed", "source_access_pattern", "output_access_pattern", "sort_input_indices", "peer", "ddr_bytes_per_device", "peak_concurrent_ddr_bytes",
        "jettys_per_core", "max_inflight_total", "gather_ddr_bytes", "scatter_hbm_bytes", "gather_read_wave_wrs",
        "jettys_per_worker", "kernel_profile", "kernel_profile_clock_mhz", "gather_sgl_size", "trusted_get_inputs",
    ) if key in config}
    if config.get("backend") == "gather_read":
        metadata.update(gather_read_wave_settings(argparse.Namespace(**config)))
    metadata["run"] = directory.name
    metadata["device_order"] = " ".join(str(r["device"]) for r in isolated)
    metadata["device_peers"] = json.dumps(device_peers)
    aggregate_row = dict(metadata, **aggregate)
    with (directory / "aggregate.csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(aggregate_row))
        writer.writeheader()
        writer.writerow(aggregate_row)

    report = ["# 多卡 BatchGet 带宽测试", "", f"结果目录：`{directory.name}`", "",
              "带宽单位为十进制 GB/s；统计固定输入的持续 Graph 回放至完成的有效数据吞吐。", ""]
    if config:
        backend = config.get("backend", "ubmem" if config["transport"] == "ubmem" else "aiv")
        field = parallelism_field(backend)
        active = config.get("miss_count", config["requests"])
        per_device = config.get("ddr_bytes_per_device",
                                config["table_capacity"] * config["tokens_per_block"] * config["token_bytes"])
        settings = [
            ("后端 / 传输", f"{backend} / {config['transport']}"),
            ("Graph API", config.get("graph_api", "acl")),
            ("设备启动顺序", " → ".join(str(device) for device in config["devices"])),
            ("AICPU worker 数 / 卡" if field == "aicpu_workers" else "AIV 核数 / 卡", config[field]),
            ("请求容量", config.get("request_length", config["requests"])),
            ("每次 Get 有效搬运量", f"{active} × {config['token_bytes']} B = {active * config['token_bytes'] / 2**20:g} MiB"),
            ("地址表布局", f"{config['table_capacity']} 个表项，{config['tokens_per_block']} token / 块"),
            ("CPU DDR 数据区", f"每卡独立 {per_device / 2**20:g} MiB；并发合计 {len(isolated) * per_device / 2**30:g} GiB"),
            ("每阶段测量时长", f"{config['seconds']:g} s"),
            ("每卡 Graph 数 / 每轮回放次数", config.get("graphs", 1)),
            ("每张 Graph 的 BatchGet 次数", config["graph_calls"]),
            ("预热", f"{config['warmup']} 轮，每轮回放全部图后同步一次"),
            ("访问模式 / 随机种子", f"source={config.get('source_access_pattern', 'random')} output={config.get('output_access_pattern', 'contiguous')} sort={config.get('sort_input_indices', False)} seed={config['seed']}"),
            ("CPU service / 卡", "; ".join(f"{device} → {peer}" for device, peer in device_peers.items())),
        ]
        if backend == "gather_read":
            settings.append(("数据链 / worker", config.get("jettys_per_worker", 1)))
            if not config.get("device_peer_ub_devices"):
                settings.append(("CPU UB 设备", config.get("peer_ub_device") or "auto"))
        if backend == "aiv":
            settings += [(label, config[key]) for label, key in (
                ("Jetty 数 / AIV 核", "jettys_per_core"),
                ("未完成 READ 上限 / 卡", "max_inflight_total"),
            ) if key in config]
            if config.get("device_core_fe_maps"):
                if not config.get("device_peer_ub_devices"):
                    settings.append(("CPU FE 顺序", config.get("peer_ub_device") or "按服务端候选顺序"))
                settings.extend((f"设备 {device} 各核的 FE 下标", ", ".join(map(str, mapping)))
                                for device, mapping in config["device_core_fe_maps"].items())
        if backend == "aiv_gather":
            settings.append(("Gather SGL 大小", config.get("gather_sgl_size") or 6))
        if backend == "aiv_scatter":
            settings.append(("Jetty 数 / AIV 核", config.get("jettys_per_core") or "共享池（4 个）"))
        if backend in AIV_SEQUENTIAL_BACKENDS:
            settings.append(("可信 Get 输入", config.get("trusted_get_inputs", False)))
        report += ["## 测试配置", "", markdown_table(["参数", "值"], settings), ""]
        if per_device_resources:
            columns = [(name, label) for name, label in (
                ("device", "设备"), ("aiv_cores", "AIV 核数"), ("jettys_per_core", "每核 Jetty 数"),
                ("peer_ub_device", "CPU UB 设备顺序")) if name in rows[0]]
            report += ["## 每卡资源", "", markdown_table(
                [label for _, label in columns],
                [[r[name] if r[name] != "" else "自动" for name, _ in columns] for r in rows]), ""]
    device_rows = [
        (r["device"], r["peer"], f"{r['isolated_GBps']:.3f}", f"{r['concurrent_GBps']:.3f}",
         f"{r['retained_percent']:.2f}", f"{r['drop_percent']:.2f}") for r in rows
    ]
    device_rows.append(("各卡相加", "—", f"{aggregate['isolated_sum_GBps']:.3f}",
                        f"{aggregate['concurrent_sum_GBps']:.3f}", "—", "—"))
    report += ["## 每卡带宽", "",
               markdown_table(["设备", "CPU service", "独立 GB/s", "并发 GB/s", "保留 %", "下降 %"], device_rows), "",
               "## 总带宽与并发情况", "",
               markdown_table(["指标", "值", "单位"],
                              [(label, f"{aggregate[key]:.3f}", unit) for label, key, unit in metrics]), "",
               "并发总吞吐 = 所有卡有效搬运字节数之和 ÷（最晚结束时间 − 最早开始时间）。",
               "各卡并发带宽直接相加使用了各自的测量时长，因此可能与并发总吞吐略有差别；总保留/下降比例使用并发总吞吐计算。",
               "测量窗口共同覆盖时长取各卡主机测量窗口的交集。", ""]
    if config.get("kernel_profile"):
        headers = ["设备", "独跑 kernel 均值 GB/s", "并发 kernel 均值 GB/s", "并发 kernel P50 GB/s", "并发样本数"]
        profile_rows = [(r["device"], f"{r['isolated_kernel_mean_GBps']:.3f}", f"{r['concurrent_kernel_mean_GBps']:.3f}",
                         f"{r['concurrent_kernel_p50_GBps']:.3f}", r["concurrent_kernel_samples"]) for r in rows]
        table = markdown_table(headers, profile_rows)
        report += ["## 每卡 kernel profiling", "", table, "",
                   "每次正式回放采最后一个 Get。每个样本按最早 worker 开始至最晚 worker 结束计时。",
                   "主机持续带宽包含设备采样及每轮回读开销。各阶段和各核数据见对应设备日志。", ""]
        if config.get("backend") == "aiv_scatter":
            report += ["Scatter 的 kernel 带宽按最后一个窗口的有效字节数和设备耗时计算。", ""]
        print(f"MULTICARD_KERNEL_SUMMARY\n{table}")
    if aggregate["overlap_percent"] < 95:
        report += ["测量窗口重叠率不足 95%，需检查子进程日志后再判断带宽竞争。", ""]
    (directory / "report.md").write_text("\n".join(report))
    print("MULTICARD_AGGREGATE " + " ".join(f"{k}={v:.3f}" for k, v in aggregate.items()))
    print(f"MULTICARD_REPORT path={directory / 'report.md'}")
    if aggregate["overlap_percent"] < 95:
        raise RuntimeError("measurement windows overlapped less than 95%; inspect worker logs before judging contention")


def sweep_case(directory, field, count):
    return directory / f"{'workers' if field == 'aicpu_workers' else 'cores'}_{count}"


def write_sweep_summary(directory, counts, field="aiv_cores", device_aiv_cores=None):
    # A fixed per-device core count can differ from the sweep coordinate.
    sweep_field = f"sweep_{field}" if device_aiv_cores else field
    for filename in ("summary.csv", "aggregate.csv"):
        rows = []
        for count in counts:
            with (sweep_case(directory, field, count) / filename).open() as source:
                rows.extend(dict(row, **{sweep_field: count}) for row in csv.DictReader(source))
        with (directory / filename).open("w", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    label = "AICPU worker 数 / 卡" if field == "aicpu_workers" else "AIV 核数 / 卡"
    if device_aiv_cores:
        label = "默认 AIV 核数"
    headers = [label, "独立带宽之和 GB/s", "并发总吞吐 GB/s", "保留 %", "下降 %"]
    values = [(row[sweep_field], *(f"{float(row[key]):.3f}" for key in (
        "isolated_sum_GBps", "concurrent_wall_GBps", "retained_percent", "drop_percent"))) for row in rows]
    table = markdown_table(headers, values)
    report = ["# 多卡 BatchGet 并行度扫描", "",
              f"后端：{rows[0].get('backend', rows[0]['transport'])}；每批 {rows[0].get('miss_count', rows[0]['requests'])} × {rows[0]['token_bytes']} B；带宽单位为十进制 GB/s。",
              "", table, ""]
    if rows[0].get("device_peers"):
        report += ["## CPU service 映射", "",
                   markdown_table(["设备", "CPU service"], json.loads(rows[0]["device_peers"]).items()), ""]
    report += [f"- [{count} 详细结果]({sweep_case(directory, field, count).name}/report.md)" for count in counts]
    (directory / "report.md").write_text("\n".join(report) + "\n")
    print(f"MULTICARD_SWEEP_SUMMARY\n{table}")
    print(f"MULTICARD_REPORT path={directory / 'report.md'}")


def summarize(directory):
    config = json.loads((directory / "config.json").read_text())
    field = parallelism_field(config.get("backend", "aiv"))
    if isinstance(config[field], list):
        for count in config[field]:
            summarize(sweep_case(directory, field, count))
        write_sweep_summary(directory, config[field], field, config.get("device_aiv_cores"))
        return
    isolated = [json.loads((directory / f"isolated_{device}/device_{device}.json").read_text())
                for device in config["devices"]]
    concurrent = [json.loads((directory / f"concurrent/device_{device}.json").read_text())
                  for device in config["devices"]]
    for device, solo, shared in zip(config["devices"], isolated, concurrent):
        if solo["device"] != device or shared["device"] != device or not solo["verified"] or not shared["verified"]:
            raise RuntimeError(f"invalid saved result for device {device}")
        for result in (solo, shared):
            if "peer" in result and result["peer"] != peer_for_device(config, device):
                raise RuntimeError(f"CPU service mismatch in saved result for device {device}")
    write_summary(directory, isolated, concurrent, config)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("build_dir", type=Path)
    add_workload_arguments(parser, defaults=dict(
        request_length=4096, table_capacity=4096, tokens_per_block=128, token_bytes=656,
        miss_count=None, warmup=3, seed=20260903), request_aliases=("--requests",))
    add_backend_arguments(parser, sweep=True)
    add_kernel_profile_arguments(parser, "sample the last Get of every measured replay and report per-device kernel timing")
    parser.add_argument("--devices", nargs="+", type=int, default=list(range(8)))
    parser.add_argument("--seconds", type=float, default=10, help="measurement window per phase")
    parser.add_argument("--graph-calls", type=int, default=256, help="Get calls in each device's ACL graph (default: 256)")
    add_execution_metadata(parser)
    parser.add_argument("--peer", default=os.environ.get("KVAF_CPU_SERVICE_ADDR", "127.0.0.1:28888"),
                        help="default CPU service HOST:PORT for devices without --device-peer")
    parser.add_argument("--device-peer", action="append", type=parse_device_peer, default=[],
                        metavar="DEVICE=HOST:PORT", help="CPU service for one device; repeat for multiple devices")
    parser.add_argument("--device-aiv-cores", action="append", default=[], metavar="DEVICE=N",
                        help="AIV core count for one device; overrides the current sweep value")
    parser.add_argument("--device-npu-eids", action="append", default=[], metavar="DEVICE=EID[,EID...]",
                        help="override --npu-eids for one URMA device; repeat for multiple devices")
    parser.add_argument("--device-peer-ub-device", dest="device_peer_ub_devices", action="append",
                        default=[], metavar="DEVICE=NAME[,NAME...]",
                        help="ordered CPU UB device list for one URMA device")
    parser.add_argument("--device-jettys-per-core", action="append", default=[], metavar="DEVICE=N",
                        help="Jettys per AIV core for one aiv or aiv_scatter device")
    parser.add_argument("--device-core-fe-map", dest="device_core_fe_maps", action="append", default=[], metavar="DEVICE=FE[,FE...]",
                        help="per-core CPU FE indices for this device (AIV Direct Get); repeat per device")
    parser.add_argument("--ready-timeout", type=float, default=600)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--summarize", type=Path,
                        help="regenerate tables from saved results without NPU execution")
    configure_backend_help(parser, argv)
    args = parser.parse_args(argv)
    if args.summarize is not None:
        try:
            summarize(args.summarize.resolve())
        except Exception as error:
            print(f"MULTICARD_SUMMARY_FAILED {error}", file=sys.stderr)
            return 1
        return 0
    resolve_backend(args, parser, default_backend="ubmem", sweep=True)
    field = parallelism_field(args.backend)
    if args.kernel_profile and args.backend == "aiv_gather":
        parser.error("AIV Gather device profiling requires single-card eager sync-call execution")
    if args.kernel_profile and field == "aiv_cores" and args.kernel_profile_clock_mhz <= 0:
        parser.error("--kernel-profile-clock-mhz must be positive")
    counts = args.parallelism
    if not counts or len(set(counts)) != len(counts):
        counts_help = "distinct core counts" if args.backend in AIV_SEQUENTIAL_BACKENDS else "distinct positive counts"
        parser.error(f"--{field.replace('_', '-')} requires {counts_help}")
    if args.miss_count <= 0:
        parser.error("sustained bandwidth requires positive --miss-count")
    if args.graph_calls <= 0:
        parser.error("--graph-calls must be positive")
    if len(args.devices) < 2 or len(set(args.devices)) != len(args.devices) or min(args.devices) < 0:
        parser.error("--devices requires at least two distinct nonnegative device IDs")
    resolve_device_peers(args, parser)
    if args.device_npu_eids and args.transport != "urma":
        parser.error("--device-npu-eids applies only to URMA")
    if args.device_aiv_cores and field != "aiv_cores":
        parser.error("--device-aiv-cores requires an AIV backend")
    if args.device_jettys_per_core and args.backend not in ("aiv", "aiv_scatter"):
        parser.error("--device-jettys-per-core requires --backend aiv or aiv_scatter")
    for dest, option, convert in (
        ("device_aiv_cores", "--device-aiv-cores", int),
        ("device_npu_eids", "--device-npu-eids", parse_npu_eids),
        ("device_peer_ub_devices", "--device-peer-ub-device", str),
        ("device_jettys_per_core", "--device-jettys-per-core", int),
        ("device_core_fe_maps", "--device-core-fe-map", parse_core_fe_map),
    ):
        setattr(args, dest, device_overrides(getattr(args, dest), args.devices, option, convert, parser))
    for count in counts:
        error = validate_parallelism(args.backend, count)
        if error:
            parser.error(error)
        for device in args.devices:
            error = validate_workload(worker_options(args, device, count))
            if error:
                parser.error(f"device {device}: {error}")
    for name in ("seconds", "ready_timeout"):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    args.build_dir = args.build_dir.resolve()
    directory = (args.output or Path.cwd() / time.strftime(f"kvaf_multicard_{args.backend}_%Y%m%d_%H%M%S")).resolve()
    directory.mkdir(parents=True)
    config = vars(args).copy()
    config.update(graph_api="acl", graphs=1)
    config.pop("summarize")
    config.pop("device_peer")
    config.pop("parallelism")
    config.pop("aicpu_workers" if field == "aiv_cores" else "aiv_cores")
    if args.backend != "aiv_gather":
        config.pop("gather_sgl_size")
    if args.backend not in AIV_SEQUENTIAL_BACKENDS:
        config.pop("trusted_get_inputs")
    config["requests"] = args.request_length  # Existing report consumers use this capacity field.
    config["build_dir"] = str(args.build_dir)
    config["output"] = str(directory)
    config["ddr_bytes_per_device"] = args.table_capacity * args.tokens_per_block * args.token_bytes
    config["peak_concurrent_ddr_bytes"] = len(args.devices) * config["ddr_bytes_per_device"]
    config[field] = counts if len(counts) > 1 else counts[0]
    (directory / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(f"MULTICARD_CONFIG execution_mode={args.execution_mode} backend={args.backend} transport={args.transport} "
          f"devices={args.devices} {field}={counts} graph_api=acl graph_calls={args.graph_calls} "
          f"ddr_bytes_per_device={config['ddr_bytes_per_device']} "
          f"peak_concurrent_ddr_bytes={config['peak_concurrent_ddr_bytes']} "
          f"timing=sustained_graph_replay_to_completion profiling_enabled={int(args.kernel_profile)} units=decimal_GBps", flush=True)
    print(f"MULTICARD_RESULTS path={directory}", flush=True)
    try:
        for count in counts:
            args.parallelism = count
            setattr(args, field, count)
            case = sweep_case(directory, field, count) if len(counts) > 1 else directory
            if case != directory:
                case.mkdir()
                (case / "config.json").write_text(json.dumps(dict(config, **{field: count}, output=str(case)), indent=2) + "\n")
            print(f"MULTICARD_SWEEP_BEGIN {field}={count}", flush=True)
            isolated = [run_group(args, [device], case / f"isolated_{device}")[0] for device in args.devices]
            concurrent = run_group(args, args.devices, case / "concurrent")
            case_config = dict(config, **{field: count}, output=str(case))
            if args.backend in ("aiv", *AIV_SEQUENTIAL_BACKENDS) or args.device_aiv_cores:
                resource_fields = ("aiv_cores", "jettys_per_core") if args.backend == "aiv" or args.device_jettys_per_core else ("aiv_cores",)
                for name in resource_fields:
                    values = {result[name] for result in isolated + concurrent}
                    case_config[name] = values.pop() if len(values) == 1 else "per-device"
                (case / "config.json").write_text(json.dumps(case_config, indent=2) + "\n")
            write_summary(case, isolated, concurrent, case_config)
        if len(counts) > 1:
            write_sweep_summary(directory, counts, field, args.device_aiv_cores)
    except (Exception, KeyboardInterrupt) as error:
        print(f"MULTICARD_FAILED {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
