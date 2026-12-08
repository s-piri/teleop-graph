"""End-to-end recording with synthetic camera and hand; never opens hardware."""
import argparse
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch
import numpy as np

spec = importlib.util.spec_from_file_location("grip_bench", Path(__file__).resolve().parents[1] / "tools/grip_bench.py")
gb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gb)


class FakeCamera:
    def release(self):
        pass


class FakeHand:
    def get_joint_actual_effort(self):
        return np.full((5, 4), .2)

    def get_joint_actual_position(self):
        return np.full((5, 4), .1)


class RecordingTests(unittest.TestCase):
    def test_record_with_marker_and_fake_devices(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = argparse.Namespace(out=tmp, no_hand=False, drive="hold", effort_hz=100,
                calibration_json=json.dumps(dict(unit="g", pose="p1", contact="down")),
                stdin_control=True, status_json=True, duration=.35, roi_height=120, save="roi")
            img = np.zeros((40, 100, 3), dtype=np.uint8)
            def frame(cap):
                time.sleep(.02)
                return time.monotonic(), img
            output = io.StringIO()
            marker = io.StringIO(json.dumps(dict(type="segment", action="start", cycle="1")) + "\n")
            with patch.object(gb, "load_roi", return_value=dict(mode="2k15", corners=[], layout={})), \
                 patch.object(gb, "open_zed", return_value=FakeCamera()), \
                 patch.object(gb, "read_frame", side_effect=frame), \
                 patch.object(gb, "read_scale", return_value=(img, "100.0", 100.0)), \
                 patch.object(gb, "start_hand", return_value=(FakeHand(), {}, lambda: None)), \
                 patch("sys.stdin", marker), patch("sys.stdout", output):
                gb.record(args, {"hand": {}, "cameras": {"global": {"device": "FAKE"}}})
            root = Path(tmp)
            for name in ("effort.csv", "scale.csv", "merged.csv", "meta.json", "segments.csv", "markers.jsonl", "calibration.json"):
                self.assertTrue((root/name).exists(), name)
            meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["segments"]["count"], 1)
            self.assertEqual(meta["segments"]["candidates"], 0)  # unfinished/short never passes
            self.assertGreater(meta["effort"]["samples"], 5)
            self.assertIn('"force_n": 0.980665', output.getvalue())


if __name__ == "__main__":
    unittest.main()
