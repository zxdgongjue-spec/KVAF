"""All Get paths accept large batches; workspace windows and Put remain bounded."""
import argparse
from contextlib import contextmanager, nullcontext, redirect_stderr, redirect_stdout
import csv
from io import StringIO
import json
import os
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import batch_get_multicard_perf as multicard
import test_npu_batch_get_perf as perf

from utils import multicard as multicard_worker
from utils.get_options import (
    add_backend_arguments, add_workload_arguments, gather_read_wave_settings,
    resolve_backend, validate_workload, workload_command,
)
from utils.perf_execution import BenchmarkExecution
from utils.batch_get_csv import BatchGetCsv, METRICS, SUMMARY_FIELDS


def workload(backend, count):
    parser = argparse.ArgumentParser()
    add_backend_arguments(parser)
    add_workload_arguments(parser)
    args = parser.parse_args(["--backend", backend, "--request-length", str(count),
                              "--token-bytes", "1", "--tokens-per-block", "1"])
    resolve_backend(args, parser)
    return args


class WindowOptions(unittest.TestCase):
    def test_gather_read_wave_limits_forwarding_and_csv(self):
        kvaf = SimpleNamespace(PutExecutionConfig=lambda *a: a, GetExecutionConfig=lambda *a: a,
                               ExecutionResources=lambda **kw: kw)
        self.assertIsNone(workload("gather_read", 1000000).gather_read_wave_wrs)
        for limit in (1, 31, 32, 64, 96, 128, 256, 512, 4096):
            args = workload("gather_read", 1000000)
            args.gather_read_wave_wrs = limit
            self.assertIsNone(validate_workload(args))
            parser = argparse.ArgumentParser()
            add_backend_arguments(parser)
            add_workload_arguments(parser)
            child = parser.parse_args(workload_command(args))
            resolve_backend(child, parser)
            self.assertEqual(child.gather_read_wave_wrs, limit)
            run = BenchmarkExecution(kvaf, executor="aicpu", algorithm="gather", gather_read_wave_wrs=limit)
            self.assertEqual(run.runtime_kwargs["get_resources"][0][1]["gather_read_wave_wrs"], limit)
            self.assertNotIn("gather_read_wave_wrs", run.runtime_kwargs["put_resources"][0][1])
        for limit in (-1, 0, 4097, 1 << 32):
            args.gather_read_wave_wrs = limit
            self.assertIsNotNone(validate_workload(args))
            with self.assertRaisesRegex(ValueError, "gather_read_wave_wrs"):
                BenchmarkExecution(kvaf, executor="aicpu", algorithm="gather", gather_read_wave_wrs=limit)
        for backend in ("aiv", "ubmem", "cpu_push_scatter"):
            args = workload(backend, 8192)
            self.assertNotIn("--gather-read-wave-wrs", workload_command(args))
            args.gather_read_wave_wrs = 64
            self.assertIsNotNone(validate_workload(args))
        with self.assertRaisesRegex(ValueError, "requires AICPU Gather"):
            BenchmarkExecution(kvaf, gather_read_wave_wrs=64)
        with patch.dict(os.environ, {"KVAF_BATCH_GET_GATHER_READ_WAVE_WRS": "96"}):
            self.assertEqual(workload("gather_read", 1000000).gather_read_wave_wrs, 96)
        with tempfile.TemporaryDirectory() as directory:
            args = workload("gather_read", 1000000)
            args.output_dir = Path(directory)
            args.kernel_profile = False
            args.gather_read_wave_wrs = 64
            report = BatchGetCsv(args)
            report.add_summary("graph", {})
            report.write()
            with report.summary_path.open(newline="") as output:
                row = next(csv.DictReader(output))
                self.assertEqual(row["gather_read_wave_wrs"], "64")
                self.assertEqual(row["gather_read_wave_wrs_mode"], "fixed")

    def test_gather_read_auto_default_and_child_command(self):
        kvaf = SimpleNamespace(PutExecutionConfig=lambda *a: a, GetExecutionConfig=lambda *a: a,
                               ExecutionResources=lambda **kw: kw)
        args = workload("gather_read", 1000000)
        self.assertEqual(args.jettys_per_worker, 1)
        for count in (0, 8191, 8192, 8193, 1000000):
            args.miss_count = count
            self.assertIsNone(validate_workload(args))
            expected = 512 if count <= 8192 else 64
            self.assertEqual(gather_read_wave_settings(args), dict(
                gather_read_wave_wrs=expected, gather_read_wave_wrs_mode="auto"))
            self.assertIsNone(args.gather_read_wave_wrs)
            command = workload_command(args)
            self.assertNotIn("--gather-read-wave-wrs", command)
            parser = argparse.ArgumentParser()
            add_backend_arguments(parser)
            add_workload_arguments(parser)
            child = parser.parse_args(command)
            resolve_backend(child, parser)
            self.assertIsNone(child.gather_read_wave_wrs)
            self.assertEqual(child.miss_count, count)
            self.assertEqual(child.jettys_per_worker, 1)
        run = BenchmarkExecution(kvaf, executor="aicpu", algorithm="gather")
        self.assertNotIn("gather_read_wave_wrs", run.runtime_kwargs["get_resources"][0][1])
        self.assertEqual(run.runtime_kwargs["get_resources"][0][1]["jettys"], 1)
        for count, limit in ((1000000, 512), (8192, 64)):
            args.miss_count, args.gather_read_wave_wrs = count, limit
            self.assertEqual(gather_read_wave_settings(args), dict(
                gather_read_wave_wrs=limit, gather_read_wave_wrs_mode="fixed"))

    def test_gather_read_auto_csv(self):
        with tempfile.TemporaryDirectory() as directory:
            args = workload("gather_read", 1000000)
            args.output_dir = Path(directory)
            args.kernel_profile = False
            for count, expected in ((8192, "512"), (8193, "64")):
                args.miss_count = count
                report = BatchGetCsv(args)
                report.add_summary("graph", {})
                report.write()
                with report.summary_path.open(newline="") as output:
                    row = next(csv.DictReader(output))
                self.assertEqual(row["gather_read_wave_wrs"], expected)
                self.assertEqual(row["gather_read_wave_wrs_mode"], "auto")

    def test_large_direct_get(self):
        for backend in ("aiv", "ubmem"):
            for count in (65537, 130815, 1000000, (1 << 31) - 1):
                self.assertIsNone(validate_workload(workload(backend, count)))
            self.assertIsNotNone(validate_workload(workload(backend, 1 << 31)))

    def test_large_aicpu_get(self):
        for backend in ("gather_read", "cpu_push_scatter"):
            for count in (65536, 65537, 1000000):
                self.assertIsNone(validate_workload(workload(backend, count)))
            self.assertIsNotNone(validate_workload(workload(backend, 1 << 31)))

    def test_benchmark_resources_and_put_limit(self):
        kvaf = SimpleNamespace(PutExecutionConfig=lambda *a: a, GetExecutionConfig=lambda *a: a,
                               ExecutionResources=lambda **kw: kw)
        for transport in ("urma", "ubmem"):
            run = BenchmarkExecution(kvaf, transport=transport, get_capacity=1000000, max_inflight_total=0)
            self.assertEqual(run.get_capacity, 1000000)
            with self.assertRaisesRegex(ValueError, "Put request"):
                BenchmarkExecution(kvaf, transport=transport, put_capacity=65537)
        for algorithm in ("gather", "scatter"):
            run = BenchmarkExecution(kvaf, executor="aicpu", algorithm=algorithm, get_capacity=65537)
            self.assertEqual(run.get_capacity, 65537)

    def test_workspace_budgets_and_child_command(self):
        kvaf = SimpleNamespace(PutExecutionConfig=lambda *a: a, GetExecutionConfig=lambda *a: a,
                               ExecutionResources=lambda **kw: kw)
        for backend, algorithm, name in (("gather_read", "gather", "gather_ddr_bytes"),
                                         ("cpu_push_scatter", "scatter", "scatter_hbm_bytes")):
            args = workload(backend, 1000000)
            self.assertEqual(getattr(args, name), 0)
            setattr(args, name, 64 << 20)
            self.assertIsNone(validate_workload(args))
            command = workload_command(args)
            self.assertIn("--" + name.replace("_", "-"), command)
            run = BenchmarkExecution(kvaf, executor="aicpu", algorithm=algorithm,
                                     get_cores=5, put_cores=1, **{name: 64 << 20})
            self.assertEqual(run.runtime_kwargs["get_resources"][0][1][name], 64 << 20)
            self.assertEqual(run.runtime_kwargs["get_resources"][0][1]["cores"], 5)
            self.assertEqual(run.runtime_kwargs["put_resources"][0][1]["cores"], 1)
            setattr(args, name, -1)
            self.assertIsNotNone(validate_workload(args))
            with self.assertRaises(ValueError):
                BenchmarkExecution(kvaf, **{name: 1})
            with self.assertRaises(ValueError):
                BenchmarkExecution(kvaf, executor="aicpu", algorithm=algorithm, **{name: 1 << 64})

    def test_aicpu_read_only_resources_and_arguments(self):
        kvaf = SimpleNamespace(PutExecutionConfig=lambda *a: a, GetExecutionConfig=lambda *a: a,
                               ExecutionResources=lambda **kw: kw)
        options = ["--backend", "gather_read", "--aicpu-read-only", "--graph"]
        args = perf.parse_args(options)
        self.assertIsNone(perf.validate_args(args))
        self.assertEqual(perf.profile_methods(args), ())
        self.assertTrue(perf.profile_methods(perf.parse_args(options + ["--kernel-profile"])))
        self.assertIn("--aicpu-read-only", workload_command(args))
        execution = perf.benchmark_execution(args, kvaf)
        self.assertTrue(execution.runtime_kwargs["get_resources"][0][1]["aicpu_read_only"])
        self.assertNotIn("aicpu_read_only", execution.runtime_kwargs["put_resources"][0][1])
        incompatible = perf.parse_args(["--backend", "ubmem", "--aicpu-read-only"])
        self.assertIn("requires --backend gather_read", perf.validate_args(incompatible))

    def test_aicpu_read_only_single_sge_size_is_forwarded(self):
        kvaf = SimpleNamespace(PutExecutionConfig=lambda *a: a, GetExecutionConfig=lambda *a: a,
                               ExecutionResources=lambda **kw: kw)
        options = ["--backend", "gather_read", "--aicpu-read-only", "--token-bytes", "65536"]
        args = perf.parse_args(options + ["--gather-sgl-size", "1"])
        self.assertIsNone(perf.validate_args(args))
        child = perf.parse_args(workload_command(args))
        self.assertEqual(child.gather_sgl_size, 1)
        self.assertEqual(child.token_bytes, 65536)
        execution = perf.benchmark_execution(child, kvaf)
        self.assertEqual(execution.runtime_kwargs["get_resources"][0][1]["gather_sgl_size"], 1)
        self.assertNotIn("gather_sgl_size", execution.runtime_kwargs["put_resources"][0][1])
        for size in (0, 7):
            invalid = perf.parse_args(options + ["--gather-sgl-size", str(size)])
            self.assertEqual(perf.validate_args(invalid), "gather-sgl-size must be in [1, 6]")
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            perf.parse_args(["--backend", "gather_read", "--gather-sgl-size", "1"])

    def test_sgl_read_repeats_forwarding_and_validation(self):
        kvaf = SimpleNamespace(PutExecutionConfig=lambda *a: a, GetExecutionConfig=lambda *a: a,
                               ExecutionResources=lambda **kw: kw)
        args = perf.parse_args(["--backend", "gather_read", "--aicpu-read-only", "--aicpu-read-repeats", "256"])
        self.assertIsNone(validate_workload(args))
        child = perf.parse_args(workload_command(args))
        run = perf.benchmark_execution(child, kvaf)
        self.assertEqual(run.runtime_kwargs["get_resources"][0][1]["aicpu_read_repeats"], 256)
        for repeats in (0, 65537):
            args.aicpu_read_repeats = repeats
            self.assertIn("aicpu-read-repeats", validate_workload(args))
        args.aicpu_read_repeats, args.aicpu_read_only = 256, False
        self.assertIn("requires --aicpu-read-only", validate_workload(args))


@patch.dict(os.environ, {}, clear=True)
class AivSequentialOptions(unittest.TestCase):
    def test_child_command_round_trip_and_resource_budgets(self):
        kvaf = SimpleNamespace(PutExecutionConfig=lambda *a: a, GetExecutionConfig=lambda *a: a,
                               ExecutionResources=lambda **kw: kw)
        for algorithm, cli, budget in (
            ("gather", ["--gather-sgl-size", "5"], {"gather_sgl_size": 5}),
            ("scatter", ["--jettys-per-core", "4"], {"jettys": 4}),
        ):
            backend = f"aiv_{algorithm}"
            with self.subTest(backend=backend):
                parser = argparse.ArgumentParser()
                add_backend_arguments(parser, sweep=True)
                add_workload_arguments(parser)
                parent = parser.parse_args(["--backend", backend, "--aiv-cores", "8", "--trusted-get-inputs", *cli])
                resolve_backend(parent, parser, sweep=True)
                parent.parallelism = parent.parallelism[0]
                args = perf.parse_args(workload_command(parent))
                self.assertIsNone(perf.validate_args(args))
                run = perf.benchmark_execution(args, kvaf, "get.o", "put.o")
                self.assertEqual(run.runtime_kwargs["get_resources"], [
                    (("urma", "aiv", algorithm), dict(cores=8, request_capacity=args.request_length,
                                                     kernel_path="get.o", trusted_get_inputs=True, **budget)),
                ])
                self.assertEqual(run.runtime_kwargs["put_resources"], [
                    (("urma", "aiv"), dict(cores=0, jettys=0, request_capacity=args.populate_chunk_entries,
                                           kernel_path="put.o")),
                ])
                self.assertEqual(run.output_binding, "not-needed")
                self.assertNotIn("output_lease", run.get_kwargs)
                for cli in ([], ["--aiv-cores", "0"]):
                    args = perf.parse_args(["--backend", backend, *cli])
                    self.assertIsNone(perf.validate_args(args))
                    run = perf.benchmark_execution(args, kvaf)
                    expected = {"jettys": 0} if algorithm == "scatter" else {}
                    self.assertEqual(run.runtime_kwargs["get_resources"][0][1], dict(
                        cores=0, request_capacity=args.request_length, kernel_path="", **expected))
                    self.assertFalse(args.trusted_get_inputs)

    def test_backend_specific_environment_and_cli_overrides(self):
        with patch.dict(os.environ, {"KVAF_AIV_GATHER_SGL_SIZE": "4", "KVAF_SCATTER_JETTYS_PER_CORE": "3",
                                     "KVAF_GATHER_TRUSTED_INPUTS": "1"}):
            gather = perf.parse_args(["--backend", "aiv_gather", "--no-trusted-get-inputs"])
            self.assertEqual(gather.gather_sgl_size, 4)
            self.assertIsNone(gather.jettys_per_core)
            self.assertFalse(perf.parse_args(workload_command(gather)).trusted_get_inputs)
            scatter = perf.parse_args(["--backend", "aiv_scatter"])
            self.assertEqual(scatter.jettys_per_core, 3)
            self.assertIsNone(scatter.gather_sgl_size)
            self.assertTrue(scatter.trusted_get_inputs)
            self.assertIsNone(perf.parse_args(["--backend", "aiv"]).jettys_per_core)
            self.assertIsNone(perf.parse_args(["--backend", "aiv"]).gather_sgl_size)

    def test_sequential_validation(self):
        for backend, options, error in (
            ("aiv_gather", ["--aiv-cores", "9"], "aiv-cores"),
            ("aiv_scatter", ["--aiv-cores", "-1"], "aiv-cores"),
            ("aiv_scatter", ["--token-bytes", "65536"], "token-bytes"),
            ("aiv_gather", ["--npu-eids", "1" * 32 + "," + "2" * 32], "one NPU EID"),
            ("aiv_gather", ["--gather-sgl-size", "0"], "gather-sgl-size"),
            ("aiv_gather", ["--gather-sgl-size", "7"], "gather-sgl-size"),
            ("aiv_scatter", ["--jettys-per-core", "0"], "jettys-per-core"),
            ("aiv_scatter", ["--jettys-per-core", "33"], "jettys-per-core"),
            ("aiv_scatter", ["--aiv-cores", "8", "--jettys-per-core", "5"], "at most 32"),
            ("aiv_gather", ["--kernel-profile"], "--execution eager --get-timing sync-call"),
            ("aiv_gather", ["--kernel-profile", "--execution", "both", "--get-timing", "sync-call"],
             "--execution eager --get-timing sync-call"),
        ):
            with self.subTest(backend=backend, options=options):
                self.assertIn(error, perf.validate_args(perf.parse_args(["--backend", backend, *options])))
        for backend, options, error in (
            ("aiv_gather", ["--jettys-per-core", "3"], "one control and one data Jetty"),
            ("aiv_gather", ["--max-inflight-total", "0"], "only for --backend aiv"),
            ("aiv_scatter", ["--max-inflight-total", "2048"], "only for --backend aiv"),
            ("aiv_scatter", ["--gather-sgl-size", "4"], "requires --backend aiv_gather"),
            ("aiv", ["--no-trusted-get-inputs"], "require aiv_gather or aiv_scatter"),
            ("aiv_scatter", ["--graph-api", "torch"], "requires --graph-api acl"),
            ("aiv_gather", ["--graph", "--graph-api", "torch"], "requires --graph-api acl"),
        ):
            err = StringIO()
            with self.subTest(backend=backend, options=options), redirect_stderr(err):
                with self.assertRaises(SystemExit):
                    perf.parse_args(["--backend", backend, *options])
                self.assertIn(error, err.getvalue())
        self.assertIsNone(perf.parse_args(["--backend", "aiv_gather", "--jettys-per-core", "2"]).jettys_per_core)

    def test_get_and_put_kernel_paths(self):
        base = Path("example-build/bin")
        put = base / "kvaf_execute_batch_put_kernels.o"
        with patch.dict(os.environ, {"KVAF_BATCH_GET_KERNEL": str(base / "kvaf_execute_batch_get_kernels.o")}):
            for backend, name in (("aiv_gather", "gather"), ("aiv_scatter", "scatter"),
                                  ("aiv", "execute"), ("ubmem", "execute")):
                expected = (base / f"kvaf_{name}_batch_get_kernels.o", put)
                self.assertEqual(perf.resolve_kernel_paths(perf.parse_args(["--backend", backend])), expected)
                self.assertEqual(perf.resolve_kernel_paths(perf.parse_args(
                    ["--backend", backend, "--build-dir", str(base.parent)])), expected)
        with patch.dict(os.environ, {"KVAF_BATCH_GET_KERNEL": "custom-get.o", "KVAF_BATCH_PUT_KERNEL": "custom-put.o"}):
            self.assertEqual(perf.resolve_kernel_paths(perf.parse_args(["--backend", "aiv_scatter"])),
                             (Path("custom-get.o"), Path("custom-put.o")))

    def test_multicard_reports_resolved_cores_and_backend_options(self):
        def run_group(args, devices, _directory):
            self.assertIsNone(args.parallelism)
            child = perf.parse_args(workload_command(args))
            self.assertEqual(child.jettys_per_core, 3)
            self.assertTrue(child.trusted_get_inputs)
            return [dict(device=device, aiv_cores=4, bandwidth_GBps=1, payload_bytes=10**9,
                         start=1.0, end=2.0) for device in devices]

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "report"
            with patch.object(multicard, "run_group", side_effect=run_group) as worker, redirect_stdout(StringIO()):
                self.assertEqual(multicard.main(["build-npu", "--backend", "aiv_scatter", "--devices", "1", "2",
                                                 "--jettys-per-core", "3", "--trusted-get-inputs",
                                                 "--output", str(output)]), 0)
            self.assertEqual(worker.call_count, 3)
            config = json.loads((output / "config.json").read_text())
            self.assertEqual(config["aiv_cores"], 4)
            self.assertEqual(config["graph_api"], "acl")
            with (output / "aggregate.csv").open(newline="") as source:
                row = next(csv.DictReader(source))
            self.assertEqual(row["backend"], "aiv_scatter")
            self.assertEqual(row["jettys_per_core"], "3")
            self.assertEqual(row["max_inflight_total"], "")

    def test_multicard_forwards_opt_in_profiling_to_all_workers(self):
        for enabled in (False, True):
            def launch(command, *, env, **_):
                device = int(env["DEVICE_ID"])
                args = perf.parse_args(command[2:])
                self.assertEqual(args.kernel_profile, enabled)
                self.assertIsNone(perf.validate_args(args))
                self.assertEqual(bool(perf.profile_methods(args)), enabled)
                args.contention_result.write_text(json.dumps(dict(
                    device=device, verified=True, bandwidth_GBps=1, payload_bytes=10**9, start=1.0, end=2.0,
                )))
                (args.contention_control_dir / f"ready_{device}").touch()
                return Mock(returncode=0, **{"poll.return_value": 0})

            with self.subTest(enabled=enabled), tempfile.TemporaryDirectory() as directory:
                output = Path(directory) / "report"
                options = ["build-npu", "--backend", "gather_read", "--devices", "6", "7", "--output", str(output)]
                if enabled:
                    options.append("--kernel-profile")
                with patch.object(multicard.subprocess, "Popen", side_effect=launch) as popen, redirect_stdout(StringIO()):
                    self.assertEqual(multicard.main(options), 0)
                self.assertEqual([c.kwargs["env"]["DEVICE_ID"] for c in popen.call_args_list], ["6", "7", "6", "7"])
                self.assertEqual(json.loads((output / "config.json").read_text())["kernel_profile"], enabled)

        with redirect_stderr(StringIO()) as stderr, self.assertRaises(SystemExit) as error:
            multicard.main(["build-npu", "--backend", "aiv_gather", "--kernel-profile"])
        self.assertEqual(error.exception.code, 2)
        self.assertIn("unavailable for aiv_gather in ACL Graph mode", stderr.getvalue())

    def test_aicpu_read_only_single_device_measures_one_sustained_phase(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "result"
            result = dict(device=6, calls=2048, bandwidth_GBps=70)
            with (patch.object(multicard, "run_group", return_value=[result]) as run_group,
                  redirect_stdout(StringIO()) as stdout):
                self.assertEqual(multicard.main(["build-npu", "--backend", "gather_read", "--devices", "6",
                                                 "--aicpu-read-only", "--output", str(output)]), 0)
            args, devices, phase = run_group.call_args.args
            run_group.assert_called_once()
            self.assertTrue(args.aicpu_read_only)
            self.assertEqual((devices, phase), ([6], output / "isolated_6"))
            self.assertIn("AICPU_READ_ONLY_RESULT device=6 calls=2048 bandwidth_GBps=70.000", stdout.getvalue())

    def test_multicard_gather_profiles_are_read_after_timing_with_live_leases(self):
        graph = Mock(validated=False)
        leases = [51, 52]
        lease_scope = []

        @contextmanager
        def captured(*_):
            lease_scope.extend(leases)
            try:
                yield graph, leases
            finally:
                lease_scope.clear()

        clock = Mock(side_effect=[1.0, 1.0, 1.0, 3.0, 3.0])
        replay_clock = Mock(side_effect=[1000000, 3000000])
        stages = dict.fromkeys((name + "_us" for name in perf.GATHER_OUTER + perf.GATHER_READ), 0.0)
        stages.update(
            descriptor_cache_us=0.0, scatter_us=0.0, ready_queries=1, post_calls=1, read_wqes=2, bytes=656,
            data_first_post_ns=200, data_last_cqe_ns=600, data_max_post_gap_ns=0, ready_query_ns=100,
            cpu_session=5, first_wire_sequence=42, staging_address=1234,
        )

        def snapshot(*, graph_lease):
            self.assertIn(graph_lease, lease_scope)
            self.assertEqual(clock.call_count, 5)
            self.assertEqual(graph.replay.call_count, 2)  # One validation and one timed replay.
            return [dict(device_start_ns=10, device_finish_ns=1010, stages=stages)]

        with tempfile.TemporaryDirectory() as directory:
            control = Path(directory)
            result_path = control / "device_6.json"
            args = perf.parse_args(["--backend", "gather_read", "--kernel-profile", "--device-id", "6",
                                    "--aicpu-workers", "1", "--warmup", "0", "--contention-graph-calls", "2",
                                    "--contention-control-dir", directory, "--contention-result", str(result_path)])
            (control / "start.json").write_text(json.dumps(dict(start=1.0, stop=2.0)))
            runtime = Mock()
            runtime.batch_get_kernel_profile.side_effect = snapshot
            torch = SimpleNamespace(npu=SimpleNamespace(current_stream=Mock()))

            def write_profiles(leases):
                return perf.write_multicard_profiles(args, runtime, leases)

            with (patch.object(multicard_worker, "captured_get_nodes", side_effect=captured),
                  patch.object(multicard_worker, "time", SimpleNamespace(monotonic=clock,
                                                                        perf_counter_ns=replay_clock)),
                  redirect_stdout(StringIO()) as stdout):
                multicard_worker.run_worker(object(), torch, args, runtime, Mock(get_kwargs={}), object(),
                                            Mock(), Mock(), Mock(), write_profiles=write_profiles)
            self.assertEqual(runtime.batch_get_kernel_profile.call_args_list,
                             [call(graph_lease=51), call(graph_lease=52)])
            result = json.loads(result_path.read_text())
            self.assertTrue(result["profiling_enabled"])
            self.assertEqual(result["profile_scope"], "last_graph_replay")
            self.assertEqual(result["profiled_graph_calls"], 2)
            self.assertEqual(result["calls"], 2)
            self.assertEqual(result["end"] - result["start"], 2)
            self.assertEqual(result["last_replay_host_ns"], 2000000)
            self.assertAlmostEqual(result["last_replay_host_GBps"], result["payload_bytes"] / 2000000)
            self.assertIn("observed_GBps=1.640 timing=first_data_post_to_last_observed_cqe", stdout.getvalue())
            profile_dir = control / result["profile_dir"]
            self.assertEqual({p.name for p in profile_dir.iterdir()},
                             {"profile.csv", "kernel_breakdown.csv", "worker_timeline.csv"})
            with (profile_dir / "worker_timeline.csv").open(newline="") as source:
                rows = list(csv.DictReader(source))
                self.assertEqual([(row["sample"], row["worker"]) for row in rows],
                                 [("1", "0"), ("2", "0")])
                self.assertEqual(rows[0]["first_wire_sequence"], "42")
                self.assertEqual(rows[0]["staging_address"], "1234")
                self.assertEqual(rows[0]["cpu_session"], "5")
            with (profile_dir / "kernel_breakdown.csv").open(newline="") as source:
                row = next(csv.DictReader(source))
                self.assertEqual(row["data_span_ns"], "400")
                self.assertAlmostEqual(float(row["data_observed_GBps"]), 1.64)

    def test_sgl_stream_counts_every_completed_repeat(self):
        graph = Mock(validated=False)

        @contextmanager
        def captured(*_):
            yield graph, [1, 2]

        with tempfile.TemporaryDirectory() as directory:
            control = Path(directory)
            result_path = control / "result.json"
            (control / "start.json").write_text(json.dumps(dict(start=1.0, stop=2.0)))
            args = perf.parse_args([
                "--backend", "gather_read", "--aicpu-read-only", "--aicpu-read-repeats", "256",
                "--device-id", "6", "--warmup", "0", "--request-length", "10",
                "--contention-graph-calls", "2", "--contention-control-dir", directory,
                "--contention-result", str(result_path)])
            self.assertIsNone(perf.validate_args(args))
            torch = SimpleNamespace(npu=SimpleNamespace(current_stream=Mock()))
            clock = Mock(side_effect=[1.0, 1.0, 1.0, 3.0, 3.0])
            with (patch.object(multicard_worker, "captured_get_nodes", side_effect=captured),
                  patch.object(multicard_worker, "time", SimpleNamespace(monotonic=clock)),
                  redirect_stdout(StringIO())):
                multicard_worker.run_worker(object(), torch, args, Mock(), Mock(get_kwargs={}), object(),
                                            Mock(), Mock(), Mock())
            result = json.loads(result_path.read_text())
            self.assertEqual(result["calls"], 2)
            self.assertEqual(result["payload_bytes"], 2 * 10 * 656 * 256)
            self.assertEqual(result["max_data_wr_bytes"], 3936)
            self.assertEqual(result["bandwidth_GBps"], result["payload_bytes"] / 2 / 1e9)

    def test_gather_data_span_covers_all_workers(self):
        def worker(start, finish, post, cqe):
            stages = dict.fromkeys((name + "_us" for name in perf.GATHER_OUTER + perf.GATHER_READ), 0.0)
            stages.update(ready_queries=1, bytes=656, data_first_post_ns=post, data_last_cqe_ns=cqe)
            return dict(device_start_ns=start, device_finish_ns=finish, stages=stages)

        workers = [worker(10, 800, 200, 700), worker(50, 1000, 100, 900)]
        row = perf.gather_kernel_breakdown("graph", 1, workers)
        self.assertEqual(row["data_bytes"], 1312)
        self.assertEqual(row["data_span_ns"], 800)
        self.assertAlmostEqual(row["data_observed_GBps"], 1.64)
        del workers[0]["stages"]["data_first_post_ns"]
        self.assertIsNone(perf.gather_kernel_breakdown("graph", 1, workers)["data_observed_GBps"])

    def test_profile_modes_and_eager_status(self):
        gather = ["--backend", "aiv_gather"]
        sync = ["--get-timing", "sync-call"]
        gather_methods = ("start_gather_batch_get_profile", "gather_batch_get_profile",
                          "stop_gather_batch_get_profile")
        for execution in ("eager", "both", "graph"):
            options = gather + ["--execution", execution]
            self.assertEqual(perf.profile_methods(perf.parse_args(options)), ())
            self.assertEqual(perf.profile_methods(perf.parse_args(options + sync)),
                             () if execution == "graph" else gather_methods)
        runtime = Mock()
        args = perf.parse_args(gather + sync + ["--kernel-profile"])
        self.assertIsNone(perf.validate_args(args))
        runtime.gather_batch_get_profile.return_value = {"host": {}, "cores": []}
        self.assertEqual(perf.profile_snapshot(args, runtime), {"host": {}, "cores": []})
        runtime.gather_batch_get_profile.assert_called_once_with()
        scatter = perf.parse_args(["--backend", "aiv_scatter"])
        self.assertEqual(perf.profile_methods(scatter), ("start_scatter_profile", "scatter_profile",
                                                        "stop_scatter_profile"))
        runtime.scatter_profile.return_value = [{"core": 0}]
        self.assertEqual(perf.profile_snapshot(scatter, runtime), [{"core": 0}])
        runtime.scatter_profile.assert_called_once_with(graph_lease=0)
        for args in (args, scatter):
            perf.check_get_status(args, runtime, "stream")
        runtime.check_batch_get_status.assert_not_called()
        runtime.batch_get_kernel_profile.assert_not_called()
        worker = perf.parse_args(["--backend", "aiv_scatter", "--contention-control-dir", "control"])
        self.assertEqual(perf.profile_methods(worker), ())

    def test_sequential_graph_checks_status_before_profile(self):
        for backend in ("aiv_gather", "aiv_scatter"):
            args = perf.parse_args(["--backend", backend, "--graph", "--multi-graph-check",
                                    "--aiv-cores", "1", "--warmup", "0", "--iterations", "1"])
            stream = object()
            torch = SimpleNamespace(npu=SimpleNamespace(current_stream=lambda: stream))
            runtime = Mock()
            runtime.scatter_profile.return_value = [{"core": 0}]
            graph = SimpleNamespace(leases=[42], replay_timed=lambda: .1, validated=False)
            execution = Mock(get_kwargs={})
            inputs = Mock(fixed=("indices", "offsets", "rows"))
            with (patch.object(perf, "GraphInputs", return_value=inputs),
                  patch.object(perf, "validate_graph_inputs"),
                  patch.object(perf, "captured_get", return_value=nullcontext(graph)),
                  patch.object(perf, "validate_aiv_gather_scatter_graphs") as sequential,
                  patch.object(perf, "check_graph_resource_scopes") as two_streams,
                  patch.object(perf, "check_multiple_graphs") as multiple,
                  patch.object(perf, "print_measurements") as measurements,
                  redirect_stdout(StringIO())):
                perf.run_graph_benchmark(args, runtime, torch, object(), lambda: inputs.fixed, "table",
                                         "count", "output", Mock(), execution)
            app_calls = [c for c in runtime.mock_calls if c[0] != "batch_get"]
            if backend == "aiv_scatter":
                self.assertEqual(app_calls, [call.check_batch_get_status(stream, graph_lease=42),
                                             call.scatter_profile(graph_lease=42)])
                self.assertEqual(measurements.call_args.args[3], [[{"core": 0}]])
            else:
                self.assertEqual(app_calls, [call.check_batch_get_status(stream, graph_lease=42)])
                self.assertIsNone(measurements.call_args.args[3])
            self.assertTrue(graph.validated)
            sequential.assert_called_once()
            two_streams.assert_not_called()
            multiple.assert_not_called()

    def test_device_timing_and_csv(self):
        gather_core = dict(core=0, kernel_start_cycle=100, kernel_finish_cycle=600, input_done_cycle=140,
                           descriptor_done_cycle=180, notify_done_cycle=200, ack_done_cycle=400,
                           read_done_cycle=550, ready_wait_cycles=20, read_build_cycles=30,
                           data_cq_wait_cycles=80, requests=2, data_wrs=1, window_count=1)
        scatter_core = dict(core=0, start_cycle=100, finish_cycle=600, inputs_ready_cycle=140,
                            notify_cycle=200, done_cycle=400, scatter_cycles=150, ready_wait_cycles=20,
                            requests=2, bytes=1312, window_count=2, cpu_header_ns=10, cpu_descriptor_ns=20,
                            cpu_comm_ns=200, cpu_write_ns=60, cpu_post_ns=40, cpu_cq_wait_ns=50)
        for core in (gather_core, scatter_core):
            self.assertAlmostEqual(perf.device_profile_ms([core], 1000), .0005)
        self.assertAlmostEqual(perf.device_profile_ms([scatter_core, dict(start_cycle=80, finish_cycle=650)], 1000),
                               .00057)

        for backend, options, profile, jettys, host_stage in (
            ("aiv_gather", ["--graph"], None, "", None),
            ("aiv_gather", ["--get-timing", "sync-call", "--kernel-profile"],
             {"sequence": 1, "host": {"prepare_ns": 200}, "cores": [gather_core]}, "", "prepare"),
            ("aiv_scatter", ["--graph", "--jettys-per-core", "4", "--kernel-profile"],
             [scatter_core], "4", "cpu_comm"),
        ):
            with self.subTest(backend=backend, options=options), tempfile.TemporaryDirectory() as directory:
                args = perf.parse_args(["--backend", backend, "--aiv-cores", "1", "--miss-count", "4",
                                        "--output-dir", directory, *options])
                report = BatchGetCsv(args)
                output = StringIO()
                with redirect_stdout(output):
                    perf.print_measurements(args, args.execution, [.01], None if profile is None else [profile], report)
                    report.write()
                with report.summary_path.open(newline="") as source:
                    reader = csv.DictReader(source)
                    self.assertEqual(tuple(reader.fieldnames), SUMMARY_FIELDS)
                    row = next(reader)
                self.assertEqual(row["e2e_p50_us"], "10.000000")
                self.assertEqual(row["jettys_per_core"], jettys)
                self.assertEqual(row["max_inflight_total"], "")
                if profile is None:
                    self.assertNotIn("scope=kernel", output.getvalue())
                    self.assertIn("profiling_enabled=0", output.getvalue())
                    self.assertTrue(all(row["kernel_" + metric] == "" for metric in METRICS))
                else:
                    self.assertEqual(row["kernel_p50_us"], "0.500000")
                    self.assertIn("scope=kernel", output.getvalue())
                    self.assertIn("BATCH_GET_PROFILE_CORE", output.getvalue())
                    with report.profile_path.open(newline="") as source:
                        rows = {(r["kind"], r["name"], r["metric"]): r["value"] for r in csv.DictReader(source)}
                    self.assertIn(("host", host_stage, "p50_us"), rows)
                    self.assertEqual(rows[("core", "0", "requests_mean")], "2.000")
                    self.assertEqual(rows[("stage", "ready_wait", "p50_cycles")], "20.000")
                    if backend == "aiv_scatter":
                        self.assertIn("profile_scope=last_window profiled_payload_bytes=1312", output.getvalue())
                        self.assertEqual(row["kernel_p50_GBps"], "2.624000")


if __name__ == "__main__":
    unittest.main()
