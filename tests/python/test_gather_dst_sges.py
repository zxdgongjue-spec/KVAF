"""Destination SGE coalescing keeps the Gather READ payload policy unchanged."""

from contextlib import redirect_stdout
import csv
from io import StringIO
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import batch_get_multicard_perf as controller
import test_npu_batch_get_perf as perf
from utils.batch_get_csv import BatchGetCsv
from utils.get_options import workload_command
from utils.perf_execution import BenchmarkExecution


class GatherDestinationSges(unittest.TestCase):
    def test_round_trip_and_provider_budget(self):
        kvaf = SimpleNamespace(PutExecutionConfig=lambda *a: a, GetExecutionConfig=lambda *a: a,
                               ExecutionResources=lambda **kw: kw)
        for data_mode in ("live", "prepared"):
            for mode in ("token", "coalesced"):
                with self.subTest(data_mode=data_mode, mode=mode):
                    args = perf.parse_args(["--backend", "gather_read", "--request-length", "8192",
                                            "--gather-dst-sge-mode", mode, "--gather-data-mode", data_mode])
                    self.assertIsNone(perf.validate_args(args))
                    child = perf.parse_args(workload_command(args))
                    self.assertEqual(child.gather_dst_sge_mode, mode)
                    self.assertEqual(child.gather_data_mode, data_mode)
                    run = perf.benchmark_execution(child, kvaf)
                    get = run.runtime_kwargs["get_resources"][0][1]
                    put = run.runtime_kwargs["put_resources"][0][1]
                    self.assertEqual(get.get("gather_coalesce_output_sges", False), mode == "coalesced")
                    self.assertNotIn("gather_coalesce_output_sges", put)
                    self.assertNotIn("gather_sgl_size", get)  # Tokens per READ stays at six.

    def test_reject_unsupported_backends(self):
        for backend in ("aiv", "ubmem", "cpu_push_scatter", "aiv_gather", "aiv_scatter"):
            args = perf.parse_args(["--backend", backend, "--gather-dst-sge-mode", "coalesced"])
            self.assertIsNotNone(perf.validate_args(args))
        with self.assertRaisesRegex(ValueError, "requires AICPU Gather"):
            BenchmarkExecution(object(), gather_coalesce_output_sges=True)

    def test_random_and_sorted_outputs_remain_supported(self):
        for flags in (["--output-access-pattern", "random"], ["--sort-input-indices"]):
            args = perf.parse_args(["--backend", "gather_read", "--gather-dst-sge-mode", "coalesced", *flags])
            self.assertIsNone(perf.validate_args(args))

    def test_multicard_mode_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "result"
            def run(args, devices, destination):
                self.assertEqual(args.gather_dst_sge_mode, "coalesced")
                child = perf.parse_args(workload_command(args))
                self.assertEqual(child.gather_dst_sge_mode, "coalesced")
                return [dict(device=d, verified=True, start=1., end=2., bandwidth_GBps=1.,
                             payload_bytes=10**9) for d in devices]
            with patch.object(controller, "run_group", side_effect=run), redirect_stdout(StringIO()):
                self.assertEqual(controller.main([
                    "build-npu", "--backend", "gather_read", "--devices", "6", "7",
                    "--requests", "8192", "--gather-dst-sge-mode", "coalesced", "--output", str(output),
                ]), 0)
            self.assertEqual(json.loads((output / "config.json").read_text())["gather_dst_sge_mode"], "coalesced")
            with (output / "summary.csv").open() as stream:
                self.assertTrue(all(row["gather_dst_sge_mode"] == "coalesced" for row in csv.DictReader(stream)))
            with (output / "aggregate.csv").open() as stream:
                self.assertEqual(next(csv.DictReader(stream))["gather_dst_sge_mode"], "coalesced")

    def test_single_card_csv_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            args = perf.parse_args(["--backend", "gather_read", "--gather-dst-sge-mode", "coalesced",
                                    "--output-dir", directory])
            self.assertEqual(BatchGetCsv(args).config["gather_dst_sge_mode"], "coalesced")

    def test_actual_sge_counts_are_reported_when_available(self):
        fields = ("request", "descriptor_cache", "source_write", "notify", "read", "read_setup",
                  "wr_build", "ready_wait", "post", "cq_wait", "scatter", "ack")
        stage = dict({name + "_us": 1.0 for name in fields}, ready_queries=1, read_wqes=8,
                     post_calls=1, ready_advances=1, planned_groups=1, read_sges=8)
        details = []
        with redirect_stdout(StringIO()):
            perf.print_aicpu_details(SimpleNamespace(backend="gather_read", parallelism=1),
                                     "eager", [[dict(stages=stage)]], details)
        metrics = {(name, metric): value for kind, name, metric, value in details if kind == "worker"}
        self.assertEqual(metrics[(0, "read_sges_mean")], "8.000")
        self.assertEqual(metrics[(0, "sges_per_read")], "1.000")


if __name__ == "__main__":
    unittest.main()
