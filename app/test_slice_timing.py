import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app import job_store
from app.services.orca_client import OrcaClientError, _read_slice_stream
from app.services.slice_timing import SliceTiming, slice_profile_bucket


class SliceTimingTest(unittest.TestCase):
    def test_layer_height_override_uses_separate_timing_history(self):
        self.assertNotEqual(
            slice_profile_bucket({}, b"sample"),
            slice_profile_bucket({"layer_height_mm": 0.28}, b"sample"),
        )

    def test_binary_meshes_of_equal_size_can_have_different_height_buckets(self):
        def triangle(height):
            return bytes(80) + struct.pack("<I12fH", 1, 0, 0, 0, 0, 0, 0, 1, 0, height, 0, 1, 0, 0)

        self.assertNotEqual(slice_profile_bucket({}, triangle(5)), slice_profile_bucket({}, triangle(150)))

    def test_estimate_uses_observed_milestones_and_clears_when_overdue(self):
        samples = [
            {"slicing": 75, "slice:45": 20},
            {"slicing": 80, "slice:45": 25},
            {"slicing": 100, "slice:45": 35},
        ]
        with patch("app.services.slice_timing.time.monotonic") as clock:
            timing = SliceTiming(samples, started=5)
            clock.return_value = 10
            self.assertEqual(timing.reach("slicing"), 80)
            clock.return_value = 70
            self.assertEqual(timing.reach("slice:45"), 25)
            clock.return_value = 80
            self.assertEqual(timing.estimate(), 15)
            clock.return_value = 97
            self.assertIsNone(timing.estimate())
            self.assertEqual(timing.finish(), (92, {"slicing": 87, "slice:45": 27}))

    def test_history_starts_empty_and_survives_job_removal(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.multiple(job_store, DB_PATH=str(root / "jobs.db"), JOB_FILES_DIR=root / "files"):
                job_store.init_db()
                job_id = job_store.create_job("test.stl", {}, b"sample")
                self.assertIsNone(job_store.estimate_queued_eta_seconds(1, 1))
                for elapsed in (22, 24, 30):
                    job_store.save_slice_timing("0.6:none:2", elapsed, {"slicing": elapsed - 2})
                self.assertEqual(job_store.estimate_queued_eta_seconds(1, 1), 24)
                self.assertTrue(job_store.delete_job(job_id))
                job_store.init_db()
                self.assertEqual(len(job_store.load_slice_timings("0.6:none:2")), 3)
                self.assertEqual(job_store.load_slice_timings("0.6:hips:2"), [])

    def test_single_sample_does_not_produce_estimate(self):
        timing = SliceTiming([{"slicing": 75}], started=0)
        self.assertIsNone(timing.reach("slicing"))

    def test_live_progress_produces_an_estimate_without_history(self):
        with patch("app.services.slice_timing.time.monotonic") as clock:
            clock.return_value = 10
            timing = SliceTiming([], started=10)
            timing.reach("slicing")
            clock.return_value = 20
            timing.reach("slice:34")
            self.assertEqual(timing.estimate(34), 20)
            clock.return_value = 40
            self.assertEqual(timing.estimate(34), 59)


class OrcaProgressStreamTest(unittest.TestCase):
    def test_forwards_progress_and_heartbeat_before_result(self):
        class Response:
            def iter_lines(self):
                yield b'{"total_percent":20}'
                yield b'{"heartbeat":true}'
                yield b'{"result":{"success":true}}'

        updates = []
        self.assertEqual(_read_slice_stream(Response(), updates.append, float("inf")), {"success": True})
        self.assertEqual(updates, [20, None])

    def test_rejects_stream_that_closes_without_result(self):
        class Response:
            def iter_lines(self):
                return iter([b'{"total_percent":20}'])

        with self.assertRaisesRegex(OrcaClientError, "without a result"):
            _read_slice_stream(Response(), lambda _: None, float("inf"))
