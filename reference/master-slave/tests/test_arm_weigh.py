"""臂称重的离线测试: 解码、打乱顺序、误差计算。不开 CAN。"""
import importlib.util
import struct
import unittest
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("arm_weigh", Path(__file__).resolve().parents[1] / "tools/arm_weigh.py")
aw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(aw)

C = np.array([0, .004, .0005, .003, .0002, .0004, .0003])      # 每克力矩, 仿真用


def fake(noise, hyst=0.0, seed=1):
    rng, rows, prev = np.random.default_rng(seed), [], None
    for b, m in aw.plan([0, 100, 200, 300, 500], 5, seed):
        lag = 0 if prev is None else hyst * np.sign(m - prev)     # 摩擦: 加重偏大, 减重偏小
        tau = np.full(7, 2.0) + C * (m + lag) + 0.02 * b + rng.normal(0, noise, 7)
        rows.append(dict(block=b, mass=m, prev=prev, tau=tau.tolist(), ok=True))
        prev = m
    return rows


class ArmWeighTests(unittest.TestCase):
    def test_decode_signed_and_filtered(self):
        j, v, i, q = aw.decode(0x252, struct.pack(">hhi", -5, -1681, 582))
        self.assertEqual(j, 1)
        np.testing.assert_allclose((v, i, q), (-.005, -1.681, .582))
        self.assertAlmostEqual(aw.SLOPE[1] * i / aw.GEAR[1], -7.95, places=2)     # 和真机读到的 2 号关节一致
        self.assertIsNone(aw.decode(0x2A5, b"\0" * 8))
        self.assertIsNone(aw.decode(0x251, b"\0" * 4))

    def test_every_block_has_every_mass(self):
        p = aw.plan([0, 100, 200], 4, 7)
        for b in range(4):
            self.assertEqual(sorted(m for bb, m in p if bb == b), [0, 100, 200])

    def test_clean_data_passes_and_noise_is_seen(self):
        self.assertLess(aw.analyse(fake(0.005))["mae_g"], 10)
        self.assertGreater(aw.analyse(fake(1.5))["mae_g"], 100)          # 噪声大到没法用时, 不能报合格

    def test_friction_shows_up_as_hysteresis(self):
        self.assertGreater(aw.analyse(fake(0.005, hyst=80))["hysteresis_g"], 50)

    def test_bad_rows_dropped_and_too_little_data_refused(self):
        rows = fake(0.005)
        rows[3] = dict(rows[3], ok=False, tau=[99] * 7)
        self.assertLess(aw.analyse(rows)["mae_g"], 10)
        with self.assertRaises(ValueError):
            aw.analyse([r for r in rows if r["mass"] != 0])


if __name__ == "__main__":
    unittest.main()
