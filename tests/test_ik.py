"""Geometry and motion invariants of the two-link solver."""

import json
import unittest
from pathlib import Path

import numpy as np

from walkedit.contacts import stabilize
from walkedit.ik import correct_leg, solve_leg


class LegTests(unittest.TestCase):
    def test_reach_and_bend(self):
        hip = np.array([0.0, 1.0, 0.0])
        knee = np.array([0.0, 0.5, 0.25])
        ankle = np.zeros(3)
        for x in [0.12, 3.0]:
            target = np.array([x, 0.0, 0.0])
            k, a, _ = solve_leg(hip, knee, ankle, target)
            self.assertAlmostEqual(np.linalg.norm(k - hip), np.linalg.norm(knee - hip))
            self.assertAlmostEqual(np.linalg.norm(k - a), np.linalg.norm(knee - ankle))
            if x < 1:
                np.testing.assert_allclose(a, target, atol=1e-10)
                self.assertGreater(k[2], 0)
            else:
                self.assertLess(np.linalg.norm(a - hip), np.linalg.norm(target - hip))

    def test_straight_leg_and_toe_direction(self):
        frames = np.array(
            [[[0.0, 1.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.2]]]
        )
        ids, result = correct_leg(frames, [-1, 0, 1, 2], 3, [[0.02, 0.0]])
        self.assertEqual(ids, [1, 2, 3])
        self.assertTrue(np.isfinite(result).all())
        np.testing.assert_allclose(result[0, 2] - result[0, 1], [0.0, 0.0, 0.2])

    def test_opposite_slip_cannot_be_fixed_by_shared_shift(self):
        frames = np.zeros((20, 9, 3))
        for i, sign in [(1, 1), (5, -1)]:
            frames[:, i : i + 4] = [
                [0, 0.9, 0],
                [0, 0.5, 0.25],
                [0, 0.1, 0],
                [0, 0, 0.2],
            ]
            frames[:, i : i + 4, 0] = sign * np.arange(20)[:, None] * 0.002
        data = stabilize(
            frames,
            frames,
            30,
            [4, 8],
            np.arange(20) / 30,
            parents=[-1, 0, 1, 2, 3, 0, 5, 6, 7],
        )
        self.assertEqual(data["before"], data["after"])
        self.assertLess(data["ik"]["after"], data["before"])

    def test_demo_preserves_lengths(self):
        path = Path(__file__).resolve().parents[1] / "web/walk-demo.json"
        demo = json.loads(path.read_text())
        data = demo["contact"]
        self.assertLess(data["ik"]["after"], data["before"])
        for leg in data["ik"]["legs"]:
            ids = leg["ids"]
            chain = [demo["parents"][ids[0]], *ids]
            original = np.array(demo["edited"])[:, chain]
            corrected = original.copy()
            corrected[:, 1:] = leg["positions"]
            np.testing.assert_allclose(
                np.linalg.norm(np.diff(original, axis=1), axis=2),
                np.linalg.norm(np.diff(corrected, axis=1), axis=2),
                atol=2e-6,
            )
