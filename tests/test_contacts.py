"""Model-free stance estimation and horizontal correction checks."""

import unittest

import numpy as np

from walkedit.contacts import stabilize


class ContactTests(unittest.TestCase):
    def test_slip_is_reduced_and_offset_is_bounded(self):
        track = np.zeros((60, 2, 3))
        track[:, :, 0] = np.arange(60)[:, None] * 0.003
        data = stabilize(track, track, 30, [0, 1], np.arange(60) / 30)
        self.assertEqual(data["samples"], 118)
        self.assertLess(data["after"], data["before"])
        self.assertLessEqual(np.linalg.norm(data["offsets"], axis=1).max(), 0.050001)

    def test_swing_only_has_no_metric(self):
        track = np.zeros((10, 2, 3))
        track[:, :, 0] = np.arange(10)[:, None]
        data = stabilize(track, track, 30, [0, 1], np.arange(10) / 30)
        self.assertIsNone(data["after"])
        self.assertFalse(np.any(data["offsets"]))

    def test_fast_edit_cannot_bridge_a_swing(self):
        track = np.zeros((15, 2, 3))
        track[5:10, :, 1] = 0.3
        data = stabilize(track, track[[1, 13]], 30, [0, 1], [1 / 30, 13 / 30])
        self.assertEqual(data["samples"], 0)

    def test_invalid_mapping(self):
        track = np.zeros((3, 2, 3))
        with self.assertRaises(ValueError):
            stabilize(track, track, 30, [0, 1], [0, 0.2, 0.1])
