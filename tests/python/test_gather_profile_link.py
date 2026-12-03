"""CPU/NPU Gather samples must identify the same measured wire windows."""

from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
import csv
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest

import join_gather_profiles as merger
from utils.gather_profile_link import profile_watermark, select_linked_samples


def fixture():
    link = dict(epoch=101, region=5, session=17, control_address=4096, lane=0, launch_sequence=100,
                first_sequence=112, last_sequence=112, windows=1)
    worker = dict(gather_link=link, gather_trace_stride=16, gather_trace_capacity=512, active_requests=1)
    start = profile_watermark([worker])
    worker = deepcopy(worker)
    worker["gather_link"].update(launch_sequence=228, first_sequence=240, last_sequence=240)
    worker["gather_trace"] = []
    for sequence in range(112, 241, 16):
        launch = sequence - 12
        worker["gather_trace"].append(dict(
            sequence=sequence, launch_sequence=launch, window_base=0,
            gather_link=dict(link, launch_sequence=launch, first_sequence=sequence, last_sequence=sequence),
            device_start_ns=1000, device_finish_ns=9000,
            stages=dict(spans=1, bytes=656, request_us=1, read_us=3, ready_wait_us=2)))
    measurement = dict(profile_start=start, batches=4, window=dict(start=0, stop=10),
                       stable_replays=dict(first=2, last=3, host_start=2, host_end=8))
    return [worker], measurement


def cpu_log(samples, missing=None, bad_bytes=False, with_threads=True, omit_timing=False):
    lines = []
    for sample in samples:
        if sample["sequence"] == missing:
            continue
        key = sample["gather_link"]
        labels = (f"epoch={key['epoch']} region={key['region']} session={key['session']} "
                  f"control_address={key['control_address']} "
                  f"lane={key['lane']} sequence={sample['sequence']}")
        lines.append(f"CPU_GATHER_PROFILE {labels} rows=1 bytes={1 if bad_bytes else 656} "
                     "active_threads=1 total_ns=5000 copy_ns=4000 source_copy_max_ns=3000 "
                     "address_wait_max_ns=500 group_wait_max_ns=0 prepare_ns=100 ack_ns=100 "
                     "dispatch_to_copy_ns=100 join_wait_ns=100 observed_ns=900000000000 result=ok")
        if omit_timing:
            lines[-1] = lines[-1].replace(" copy_ns=4000", "")
        if with_threads:
            lines.append(f"CPU_GATHER_THREAD_PROFILE {labels} worker=0 source_copy_ns=3000")
    return "\n".join(lines) + "\n"


class GatherCorrelation(unittest.TestCase):
    def test_filters_warmup_and_window_edges_by_replay_identity(self):
        snapshot, measurement = fixture()
        selected, coverage = select_linked_samples(snapshot, measurement, 32)
        self.assertEqual([sample["sequence"] for sample in selected], [160, 176, 192, 208])
        self.assertEqual([sample["replay"] for sample in selected], [2, 2, 3, 3])
        self.assertEqual([sample["graph_node"] for sample in selected], [15, 31, 15, 31])
        self.assertEqual(coverage["unretained_timed_samples"], 0)
        self.assertFalse(coverage["host_readback_in_measurement"])

    def test_reports_retention_loss_and_rejects_zero_stable_samples(self):
        snapshot, measurement = fixture()
        snapshot[0]["gather_trace"] = snapshot[0]["gather_trace"][-4:]
        selected, coverage = select_linked_samples(snapshot, measurement, 32)
        self.assertEqual(len(selected), 2)
        self.assertEqual(coverage["unretained_timed_samples"], 4)
        snapshot[0]["gather_trace"] = snapshot[0]["gather_trace"][-2:]
        with self.assertRaisesRegex(RuntimeError, "no linked Gather samples"):
            select_linked_samples(snapshot, measurement, 32)

    def test_rejects_old_or_unrelated_profile(self):
        with self.assertRaisesRegex(RuntimeError, "rebuild"):
            profile_watermark([dict(active_requests=1)])
        for field, value in (("epoch", 99), ("region", 99), ("session", 99),
                             ("control_address", 99), ("launch_sequence", 229)):
            snapshot, measurement = fixture()
            snapshot[0]["gather_link"][field] = value
            with self.subTest(field=field), self.assertRaises(RuntimeError):
                select_linked_samples(snapshot, measurement, 32)
        snapshot, measurement = fixture()
        snapshot[0]["gather_trace"][3]["gather_link"]["last_sequence"] += 1
        with self.assertRaisesRegex(RuntimeError, "one wire window"):
            select_linked_samples(snapshot, measurement, 32)

    def test_join_keeps_clock_domains_separate_and_checks_coverage(self):
        snapshot, measurement = fixture()
        selected, sampling = select_linked_samples(snapshot, measurement, 32)
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            cpu = base / "cpu.log"
            cpu.write_text(cpu_log(selected))
            npu = base / "device_6.profile.json"
            npu.write_text(json.dumps(dict(backend="gather_read", device=6, linked_samples=selected,
                                           linked_sampling=sampling)))
            output = base / "joined"
            with redirect_stdout(StringIO()):
                self.assertEqual(merger.main(["--cpu", str(cpu), "--npu", str(npu), "--output", str(output)]), 0)
            report = json.loads((output / "joined.json").read_text())
            self.assertEqual(report["coverage"]["matched"], 4)
            self.assertFalse(report["coverage"]["clocks_aligned"])
            with (output / "joined.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(rows[0]["npu_ready_wait_ns"], "2000")
            self.assertEqual(rows[0]["cpu_source_copy_max_ns"], "3000")
            self.assertNotIn("cpu_observed_ns", rows[0])

    def test_incomplete_samples_are_reported_without_false_matches(self):
        snapshot, measurement = fixture()
        selected, _ = select_linked_samples(snapshot, measurement, 32)
        for options, missing, invalid in ((dict(missing=160), 1, 0),
                                          (dict(bad_bytes=True), 0, 4),
                                          (dict(with_threads=False), 0, 4), (dict(omit_timing=True), 0, 4)):
            with self.subTest(options=options), tempfile.TemporaryDirectory() as directory:
                base = Path(directory)
                cpu, npu = base / "cpu.log", base / "device_6.profile.json"
                cpu.write_text(cpu_log(selected, **options))
                npu.write_text(json.dumps(dict(backend="gather_read", device=6, linked_samples=selected)))
                output = base / "joined"
                with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                    self.assertEqual(merger.main(["--cpu", str(cpu), "--npu", str(npu),
                                                 "--output", str(output)]), 2)
                coverage = json.loads((output / "joined.json").read_text())["coverage"]
                self.assertEqual((coverage["missing_cpu"], coverage["invalid"]), (missing, invalid))

    def test_duplicate_identities_are_rejected(self):
        snapshot, measurement = fixture()
        selected, _ = select_linked_samples(snapshot, measurement, 32)
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            cpu, npu = base / "cpu.log", base / "device_6.profile.json"
            text = cpu_log(selected)
            cpu.write_text(text + text)
            npu.write_text(json.dumps(dict(backend="gather_read", device=6, linked_samples=selected)))
            with self.assertRaisesRegex(ValueError, "duplicate CPU identity"):
                merger.join([cpu], [npu])
            cpu.write_text(text)
            npu.write_text(json.dumps(dict(backend="gather_read", device=6, linked_samples=selected * 2)))
            with self.assertRaisesRegex(ValueError, "duplicate NPU identity"):
                merger.join([cpu], [npu])

    def test_reused_session_and_addresses_in_distinct_regions_do_not_collide(self):
        snapshot, measurement = fixture()
        selected, _ = select_linked_samples(snapshot, measurement, 32)
        other = deepcopy(selected)
        for sample in other:
            sample["gather_link"]["region"] = 6
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            cpu = base / "cpu.log"
            cpu.write_text(cpu_log(selected) + cpu_log(other))
            first, second = base / "a.profile.json", base / "b.profile.json"
            first.write_text(json.dumps(dict(backend="gather_read", device=6, linked_samples=selected)))
            second.write_text(json.dumps(dict(backend="gather_read", device=7, linked_samples=other)))
            rows, report = merger.join([cpu], [first, second])
            self.assertEqual(report["coverage"]["matched"], 8)
            self.assertEqual({row["region"] for row in rows}, {5, 6})


if __name__ == "__main__":
    unittest.main()
