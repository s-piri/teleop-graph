import csv
import tempfile
import unittest
from pathlib import Path
from calibration import Segments, force_n, settings


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.s = Segments(self.temp.name, dict(unit="g", zero=10, pose="P01", contact="fingertip vertical"), 1000)

    def start(self, **kw):
        self.s.event(dict(action="start", cycle="1", phase="loading", split="fit", **kw), 10)

    def samples(self, missing=False, stale=False, moving=False):
        for i in range(45):
            t = 10 + i / 15
            pos = [i * 0.01 if moving else 0.1] * 20
            fb = None if missing else (t - (1 if stale else 0.01), [0.2] * 20, pos)
            self.s.sample(t, 110, fb)

    def test_units_and_tare(self):
        self.assertAlmostEqual(force_n(110, self.s.config), 0.980665)
        self.assertAlmostEqual(force_n(2, settings(dict(unit="kg"))), 19.6133)
        self.assertIsNone(force_n(float("nan"), self.s.config))
        self.assertIsNone(force_n(3, settings({})))
        with self.assertRaises(ValueError):
            settings(dict(unit="N", zero="nan"))

    def test_candidate_exports_all_joint_features(self):
        self.start(); self.samples(); self.s.event(dict(action="end"), 13)
        r = self.s.results[0]
        self.assertEqual(r["quality"], "candidate")
        self.assertAlmostEqual(r["eff_f4j3"], .2)
        self.assertEqual(r["frames"], 45)
        with (Path(self.temp.name) / "segments.csv").open(encoding="utf-8-sig") as f:
            self.assertEqual(len(list(csv.DictReader(f))), 1)

    def test_no_hand_cannot_pass(self):
        self.start(); self.samples(missing=True); self.s.finish(13)
        self.assertEqual(self.s.results[0]["quality"], "review")

    def test_stale_feedback_cannot_pass(self):
        self.start(); self.samples(stale=True); self.s.finish(13)
        self.assertEqual(self.s.results[0]["paired_frames"], 0)

    def test_motion_cannot_pass(self):
        self.start(); self.samples(moving=True); self.s.finish(13)
        self.assertIn("关节角", self.s.results[0]["reasons"])

    def test_incomplete_and_missing_ocr(self):
        self.start()
        self.s.sample(10.1, None, None)
        self.s.finish(13, incomplete=True)
        self.assertIsNone(self.s.results[0]["force_mean_n"])
        self.assertEqual(self.s.results[0]["quality"], "review")

    def test_valid_frame_count_decides_not_ratio(self):
        fb = lambda t: (t - .01, [0.2] * 20, [0.1] * 20)
        for n_read, ok in ((30, True), (29, False)):      # 77 帧里只有一部分读得出, 按帧数判, 不按比例
            s = Segments(self.temp.name, dict(unit="g", zero=10, pose="P", contact="c"), 1000)
            s.event(dict(action="start", cycle="1"), 10)
            for i in range(77):
                t = 10 + i / 15
                s.sample(t, 110 if i < n_read else None, fb(t))
            s.finish(10 + 77 / 15)
            self.assertEqual(s.results[0]["quality"] == "candidate", ok)

    def test_hand_tilt_is_recorded_and_checked(self):
        c = settings(dict(unit="g", hand_pitch_deg="-12.5", hand_roll_deg=3))
        self.assertEqual((c["hand_pitch_deg"], c["hand_roll_deg"]), (-12.5, 3.0))
        self.assertEqual(settings(c)["hand_pitch_deg"], -12.5)          # 面板和录制程序各过一遍, 结果要一样
        self.assertIsNone(settings(dict(unit="g", hand_pitch_deg="", hand_roll_deg=None))["hand_roll_deg"])
        for bad in ("abc", 91, "nan"):
            with self.assertRaises(ValueError):
                settings(dict(unit="g", hand_pitch_deg=bad))
        s = Segments(self.temp.name, dict(unit="g", hand_pitch_deg=-12, hand_roll_deg=0), 1000)
        s.event(dict(action="start", cycle="1"), 10)
        s.finish(13)
        self.assertEqual((s.results[0]["hand_pitch_deg"], s.results[0]["hand_roll_deg"]), (-12.0, 0.0))

    def test_cycle_split_cannot_leak(self):
        self.start(); self.samples(); self.s.finish(13)
        with self.assertRaises(ValueError):
            self.s.event(dict(action="start", cycle="1", split="validation"), 14)

    def test_future_frame_excluded_and_multiple_csv_rows(self):
        self.start(); self.samples()
        self.s.sample(13.5, 9999, (13.5, [10]*20, [0]*20))
        self.s.finish(13)
        self.assertAlmostEqual(self.s.results[0]["force_mean_n"], .980665)
        self.s.event(dict(action="start", cycle="2"), 14)
        self.s.finish(14.5)
        with (Path(self.temp.name) / "segments.csv").open(encoding="utf-8-sig") as f:
            self.assertEqual(len(list(csv.DictReader(f))), 2)


if __name__ == "__main__":
    unittest.main()
