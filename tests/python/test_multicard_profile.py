"""Multi-card profiling forwards options and reads a live node after timing."""

from contextlib import contextmanager, redirect_stderr, redirect_stdout
import csv
from io import StringIO
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import batch_get_multicard_perf as controller
import test_npu_batch_get_perf as perf
from utils import multicard


class MulticardProfile(unittest.TestCase):
    def test_controller_accepts_profile_and_labels_reports(self):
        for backend in ("aiv", "gather_read"):
            with self.subTest(backend=backend), tempfile.TemporaryDirectory() as directory:
                output = Path(directory) / "results"

                def run_group(args, devices, _directory):
                    self.assertTrue(args.kernel_profile)
                    self.assertEqual(args.kernel_profile_clock_mhz, 800)
                    result = dict(verified=True, start=1.0, end=2.0, bandwidth_GBps=1,
                                  payload_bytes=10**9, aiv_cores=4, jettys_per_core=1,
                                  max_inflight_total=2432)
                    return [dict(result, device=device) for device in devices]

                with patch.object(controller, "run_group", side_effect=run_group), redirect_stdout(StringIO()):
                    self.assertEqual(controller.main([
                        "build-npu", "--backend", backend, "--devices", "6", "7",
                        "--requests", "8192", "--graph-calls", "256", "--seconds", "2",
                        "--kernel-profile", "--kernel-profile-clock-mhz", "800", "--output", str(output),
                    ]), 0)
                config = json.loads((output / "config.json").read_text())
                self.assertTrue(config["kernel_profile"])
                self.assertEqual(config["profile_scope"], "last_node_last_replay")
                with (output / "aggregate.csv").open() as source:
                    aggregate = next(csv.DictReader(source))
                self.assertEqual(aggregate["kernel_profile"], "True")
                self.assertEqual(aggregate["profile_scope"], "last_node_last_replay")
                self.assertIn("device_N.profile.json", (output / "report.md").read_text())

    def test_controller_rejects_unsupported_graph_profile_before_launch(self):
        for options in (("--backend", "aiv_gather"),
                        ("--backend", "aiv", "--kernel-profile-clock-mhz", "0")):
            with self.subTest(options=options), patch.object(controller, "run_group") as launch:
                with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                    controller.main(["build-npu", "--kernel-profile", *options])
                launch.assert_not_called()

    def test_options_reach_child_and_enable_profile_methods(self):
        for enabled in (False, True):
            with self.subTest(enabled=enabled), tempfile.TemporaryDirectory() as directory:
                args = perf.parse_args(["--backend", "gather_read", "--aicpu-workers", "2",
                                        *(["--kernel-profile"] if enabled else [])])
                args.build_dir = Path("build-npu")
                args.ready_timeout, args.seconds, args.graph_calls = 1, .1, 2
                seen = []

                def launch(command, *, env, **_kwargs):
                    child = perf.parse_args(["--build-dir", command[1], *command[2:]])
                    self.assertIsNone(perf.validate_args(child))
                    self.assertEqual(child.kernel_profile, enabled)
                    self.assertEqual(bool(perf.profile_methods(child)), enabled)
                    device = int(env["DEVICE_ID"])
                    child.contention_result.write_text(json.dumps(dict(
                        device=device, verified=True, start=1.0, end=2.0)))
                    (child.contention_control_dir / f"ready_{device}").touch()
                    seen.append(device)
                    return Mock(returncode=0, poll=Mock(return_value=0))

                with patch.object(controller.subprocess, "Popen", side_effect=launch), redirect_stdout(StringIO()):
                    controller.run_group(args, [6, 7], Path(directory) / "concurrent")
                self.assertEqual(seen, [6, 7])

    def test_worker_reads_last_node_after_window_before_graph_release(self):
        for enabled in (False, True):
            with self.subTest(enabled=enabled), tempfile.TemporaryDirectory() as directory:
                control = Path(directory)
                (control / "start.json").write_text(json.dumps(dict(start=1.0, stop=2.0)))
                args = perf.parse_args([
                    "--backend", "gather_read", "--device-id", "6", "--aicpu-workers", "2",
                    "--contention-control-dir", directory,
                    "--contention-result", str(control / "device_6.json"),
                    "--contention-graph-calls", "2", "--warmup", "1",
                    *(["--kernel-profile"] if enabled else []),
                ])
                graph = Mock(validated=False)
                torch = SimpleNamespace(npu=SimpleNamespace(current_stream=lambda: "stream"))
                clock = Mock(side_effect=([1.0, 1.0, 1.1, 1.2, 1.5, 1.6, 2.1, 2.1] if enabled else
                                          [1.0, 1.0, 1.1, 1.5, 2.1, 2.1]))
                active = []

                @contextmanager
                def capture(*_args):
                    active.append(True)
                    try:
                        yield graph, [42, 43]
                    finally:
                        active.clear()

                def collect(lease, measurement=None):
                    self.assertTrue(active)
                    self.assertTrue(graph.validated)
                    self.assertEqual(lease, 43)
                    self.assertEqual(clock.call_count, 8 if enabled else 6)
                    if enabled:
                        self.assertEqual(measurement["batches"], 2)
                        self.assertEqual(measurement["stable_replays"],
                                         dict(first=1, last=2, host_start=1.1, host_end=1.6))
                    return dict(profile_scope="last_node_last_replay")

                collector = Mock(side_effect=collect)
                with (patch.object(multicard, "captured_get_nodes", side_effect=capture),
                      patch.object(multicard.time, "monotonic", clock), redirect_stdout(StringIO())):
                    multicard.run_worker(object(), torch, args, Mock(), Mock(get_kwargs={}), "output",
                                         Mock(side_effect=["plan0", "plan1"]), Mock(), Mock(), collector,
                                         begin_profile=Mock(return_value=dict(stride=16, capacity=512)))
                result = json.loads(args.contention_result.read_text())
                self.assertEqual(result["profiling_enabled"], enabled)
                self.assertEqual(result["batches"], 2)
                self.assertEqual(result["calls"], 4)
                self.assertEqual((result["start"], result["end"]), (1.0, 2.1))
                self.assertEqual(collector.call_count, int(enabled))
                self.assertFalse(active)

    def test_gather_snapshot_keeps_worker_metrics_and_raw_data(self):
        with tempfile.TemporaryDirectory() as directory:
            args = perf.parse_args([
                "--backend", "gather_read", "--aicpu-workers", "2", "--kernel-profile",
                "--contention-control-dir", directory,
                "--contention-result", str(Path(directory) / "device_0.json"),
                "--contention-graph-calls", "8",
            ])
            stages = dict(request_us=1, descriptor_cache_us=.5, source_write_us=0, notify_us=2,
                          read_us=10, read_setup_us=1, wr_build_us=2, ready_wait_us=3,
                          post_us=1, cq_wait_us=2, scatter_us=0, ack_us=0,
                          ready_queries=6, read_wqes=8, post_calls=2, planned_groups=4, ready_advances=3)
            snapshot = [dict(device_start_ns=1000, device_finish_ns=21000, stages=stages),
                        dict(device_start_ns=2000, device_finish_ns=24000,
                             stages=dict(stages, ready_queries=10))]
            lanes = {}
            for lane, worker in enumerate(snapshot):
                identity = dict(epoch=101, region=5, session=17, control_address=4096 + lane * 64, lane=lane,
                                launch_sequence=116, first_sequence=16, last_sequence=16, windows=1)
                worker.update(gather_link=identity, gather_trace_stride=16, gather_trace_capacity=512)
                worker["gather_trace"] = [dict(
                    gather_link=dict(identity, launch_sequence=104), launch_sequence=104,
                    sequence=16, window_base=0, stages=worker["stages"],
                    device_start_ns=1000, device_finish_ns=21000)]
                lanes[lane] = dict(identity, launch_sequence=100, last_sequence=0)
            measurement = dict(profile_start=dict(launch_sequence=100, stride=16, capacity=512, lanes=lanes),
                               batches=2, window=dict(start=1, stop=3),
                               stable_replays=dict(first=1, last=2, host_start=1.3, host_end=2.5))
            runtime = Mock()
            runtime.batch_get_kernel_profile.return_value = snapshot
            with redirect_stdout(StringIO()):
                paths = perf.write_contention_profile(args, runtime, 43, measurement=measurement)
            runtime.batch_get_kernel_profile.assert_called_once_with(graph_lease=43)
            record = json.loads(Path(paths["profile_json"]).read_text())
            self.assertEqual(record["snapshot"], snapshot)
            self.assertEqual(record["graph_node"], 7)
            self.assertFalse(record["host_readback_in_measurement"])
            self.assertIsNone(record["kernel_profile_clock_mhz"])
            self.assertEqual(record["kernel_breakdown"]["last_worker"], 1)
            self.assertEqual(record["kernel_breakdown"]["kernel_ns"], 23000)
            self.assertEqual(len(record["linked_samples"]), 2)
            self.assertEqual(record["linked_samples"][0]["graph_node"], 3)
            with Path(paths["profile_csv"]).open() as source:
                rows = list(csv.DictReader(source))
            counts = {row["name"]: row["value"] for row in rows
                      if row["kind"] == "worker" and row["metric"] == "ready_queries_mean"}
            self.assertEqual(counts, {"0": "6.000", "1": "10.000"})
            self.assertTrue(all(row["profile_scope"] == "last_node_last_replay" for row in rows))

    def test_snapshot_failure_is_not_reported_as_profile_success(self):
        with tempfile.TemporaryDirectory() as directory:
            args = perf.parse_args([
                "--backend", "aiv", "--kernel-profile", "--contention-control-dir", directory,
                "--contention-result", str(Path(directory) / "device_0.json"),
            ])
            runtime = Mock()
            runtime.batch_get_kernel_profile.side_effect = RuntimeError("node has not completed")
            with self.assertRaisesRegex(RuntimeError, "node has not completed"):
                perf.write_contention_profile(args, runtime, 43)
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_direct_aiv_snapshot_exports_converted_core_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            args = perf.parse_args([
                "--backend", "aiv", "--aiv-cores", "1", "--jettys-per-core", "1",
                "--request-length", "8", "--kernel-profile", "--kernel-profile-clock-mhz", "800",
                "--contention-control-dir", directory,
                "--contention-result", str(Path(directory) / "device_0.json"),
            ])
            snapshot = [dict(
                core=0, kernel_start_cycle=100, setup_done_cycle=120, compact_done_cycle=120,
                first_doorbell_cycle=130, completion_done_cycle=180, kernel_finish_cycle=200,
                post_active_cycles=10, drain_wait_cycles=20, active_requests=8, total_posts=2,
                submitted_group_count=2, completed_group_count=2, completion_count=2,
                peak_submitted_not_drained=4, jetty_completion_wait_cycles=[0] * perf.MAX_JETTYS_PER_CORE,
                jetty_completion_polls=[0] * perf.MAX_JETTYS_PER_CORE,
            )]
            runtime = Mock()
            runtime.batch_get_kernel_profile.return_value = snapshot
            with redirect_stdout(StringIO()):
                paths = perf.write_contention_profile(args, runtime, 43)
            runtime.batch_get_kernel_profile.assert_called_once_with(graph_lease=43)
            with Path(paths["profile_csv"]).open() as source:
                rows = list(csv.DictReader(source))
            total = [row["value"] for row in rows
                     if row["kind"] == "core" and row["name"] == "0" and row["metric"] == "total_ms_mean"]
            self.assertEqual(total, ["0.000125"])
            record = json.loads(Path(paths["profile_json"]).read_text())
            self.assertEqual(record["kernel_profile_clock_mhz"], 800)
            self.assertEqual(record["snapshot"], snapshot)


if __name__ == "__main__":
    unittest.main()
