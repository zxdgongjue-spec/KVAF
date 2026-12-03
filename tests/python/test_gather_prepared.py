"""Prepared Gather is a fixed, checked staging snapshot, outside timed copies."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import batch_get_multicard_perf as controller
import test_npu_batch_get_perf as perf
from utils.batch_get_workload import request_plan_factory
from utils.get_graph import validate_graph_inputs
from utils.get_options import workload_command
from utils.perf_execution import BenchmarkExecution


class PreparedGather(unittest.TestCase):
    def test_options_forward_to_worker_and_provider(self):
        args = perf.parse_args(["--backend", "gather_read", "--request-length", "8192",
                                "--gather-data-mode", "prepared"])
        self.assertIsNone(perf.validate_args(args))
        self.assertTrue(args.fixed_request_plan)
        child = perf.parse_args(workload_command(args))
        self.assertEqual(child.gather_data_mode, "prepared")
        self.assertTrue(child.fixed_request_plan)
        kvaf = SimpleNamespace(PutExecutionConfig=lambda *a: a, GetExecutionConfig=lambda *a: a,
                               ExecutionResources=lambda **kw: kw)
        run = perf.benchmark_execution(child, kvaf)
        self.assertTrue(run.runtime_kwargs["get_resources"][0][1]["gather_prepared"])
        self.assertNotIn("gather_prepared", run.runtime_kwargs["put_resources"][0][1])
        with self.assertRaisesRegex(ValueError, "requires AICPU Gather"):
            BenchmarkExecution(kvaf, gather_prepared=True)

    def test_invalid_modes_fail_before_hardware(self):
        for options in (["--backend", "aiv"], ["--backend", "cpu_push_scatter"],
                        ["--backend", "gather_read", "--request-length", "65537"],
                        ["--backend", "gather_read", "--gather-ddr-bytes", "100000000"],
                        ["--backend", "gather_read", "--execution", "graph", "--multi-graph-check"]):
            with self.subTest(options=options):
                args = perf.parse_args([*options, "--gather-data-mode", "prepared"])
                self.assertIsNotNone(perf.validate_args(args))

    def test_live_fixed_plan_remains_a_fair_comparator(self):
        args = perf.parse_args(["--backend", "gather_read", "--fixed-request-plan"])
        self.assertEqual(args.gather_data_mode, "live")
        self.assertTrue(args.fixed_request_plan)
        self.assertIn("--fixed-request-plan", workload_command(args))

    def test_preflight_and_all_nodes_share_the_same_plan(self):
        generate = Mock(side_effect=[object(), object()])
        fixed = request_plan_factory(generate, fixed=True)
        preflight = fixed()
        self.assertTrue(all(fixed() is preflight for _ in range(256)))
        generate.assert_called_once()
        live = request_plan_factory(generate)
        self.assertIsNot(live(), preflight)

    def test_snapshot_graph_validation_keeps_shape(self):
        graph, inputs, check = Mock(), Mock(), Mock()
        validate_graph_inputs(graph, inputs, check, 8192, 3, fixed_count=True)
        self.assertEqual(graph.replay.call_count, 5)
        self.assertTrue(all(c.args == (8192,) for c in inputs.prepare.call_args_list))
        inputs.reset_mock()
        validate_graph_inputs(graph, inputs, check, 8192, 3)
        self.assertEqual([c.args[0] for c in inputs.prepare.call_args_list], [8192, 4096, 0, 1, 8192])

    def test_multicard_mode_is_recorded_and_forwarded(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "result"
            def run(args, devices, destination):
                self.assertEqual(args.gather_data_mode, "prepared")
                self.assertTrue(args.fixed_request_plan)
                self.assertIn("prepared", workload_command(args))
                return [dict(device=d, verified=True, start=1., end=2., bandwidth_GBps=1.,
                             payload_bytes=10**9) for d in devices]
            with patch.object(controller, "run_group", side_effect=run), redirect_stdout(StringIO()):
                self.assertEqual(controller.main([
                    "build-npu", "--backend", "gather_read", "--devices", "6", "7",
                    "--requests", "8192", "--gather-data-mode", "prepared", "--output", str(output),
                ]), 0)
            config = json.loads((output / "config.json").read_text())
            self.assertEqual(config["gather_data_mode"], "prepared")
            self.assertTrue(config["fixed_request_plan"])
            self.assertIn("prepared", (output / "summary.csv").read_text())


if __name__ == "__main__":
    unittest.main()
