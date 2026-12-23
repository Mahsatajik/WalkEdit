"""Refinement invariants on the real sample without checkpoint downloads."""

import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from walkedit.commands import parse_command
from walkedit.edits import CommandError, EditPlan
from walkedit.refinement import constrain, plant_feet, swing
from walkedit.sample import SAMPLE, render_sample
from walkedit.workspace import validate_edit

DATA = json.loads(SAMPLE.read_text())
SOURCE = np.array(DATA["original"])
PARENTS = DATA["parents"]


def lengths(track):
    return np.linalg.norm(track[:, 1:] - track[:, PARENTS[1:]], axis=2)


class RefinementTests(unittest.TestCase):
    def test_raise_both_arms_preserves_every_other_joint(self):
        plan = parse_command("Raise both arms above the head", EditPlan(), 4).plan
        out = constrain(SOURCE, SOURCE, PARENTS, plan.to_dict())
        self.assertTrue((out[:, [9, 13], 1] > out[:, 5:6, 1]).all())
        rest = np.delete(np.arange(22), [8, 9, 12, 13])
        np.testing.assert_array_equal(out[:, rest], SOURCE[:, rest])
        np.testing.assert_allclose(lengths(out), lengths(SOURCE), atol=1e-8)

    def test_mask_after_generation_and_retiming(self):
        base = EditPlan(speed=1.35, start=0.5, end=2, transition=0.2, motionfix="wave")
        plan = parse_command("refine left 65% forward smooth", base, 4).plan
        with (
            TemporaryDirectory() as folder,
            patch("walkedit.sample.tmed.edit", return_value=SOURCE + 1),
        ):
            path = Path(folder)
            tracks = []
            for edit in (EditPlan(1.35, 0.5, 2, 0.2), plan):
                render_sample(path, edit.to_dict())
                tracks.append(
                    np.array(json.loads((path / "joints.json").read_text())["edited"])
                )
            a, b = tracks
            rest = np.delete(np.arange(22), [8, 9])
            np.testing.assert_array_equal(a[:, rest], b[:, rest])
            self.assertGreater(abs(a[:, 9] - b[:, 9]).max(), 0.1)
            np.testing.assert_allclose(lengths(a), lengths(b), atol=0.00035)

    def test_smooth_only_generated_residual(self):
        noisy = SOURCE.copy()
        noisy[::2, 9, 0] += 0.05
        out = constrain(
            SOURCE, noisy, PARENTS, EditPlan(region="left", smooth=True).to_dict()
        )
        self.assertLess(np.std(np.diff((out - SOURCE)[:, 9, 0])), 0.005)
        np.testing.assert_array_equal(out[:, :8], SOURCE[:, :8])

    def test_half_arc_and_opposite_bones(self):
        bone = np.array([[0.0, 2.0, 0.0]])
        half = swing(bone, -bone, 0.5)
        self.assertAlmostEqual(np.linalg.norm(half), 2)
        self.assertAlmostEqual(half[0, 1], 0)

    def test_export_contains_corrected_steps(self):
        with TemporaryDirectory() as folder:
            plan = EditPlan(region="full", plant=True, reach="overhead")
            result = render_sample(Path(folder), plan.to_dict())
            tracks = json.loads((Path(folder) / "joints.json").read_text())
            self.assertNotIn("contact", tracks)
            out = np.asarray(tracks["edited"])
            stats = result["foot_drift"]
            self.assertGreater(stats["samples"], 0)
            self.assertLess(stats["after"], stats["before"])
            self.assertGreater(abs(out[:, 17] - SOURCE[:, 17]).max(), 0.001)
            np.testing.assert_array_equal(out[:, 0], SOURCE[:, 0])
            np.testing.assert_allclose(lengths(out), lengths(SOURCE), atol=0.0002)

    def test_no_contact(self):
        out = SOURCE[:2].copy()
        stats = plant_feet(out.copy(), out, 30, [21, 17], np.arange(2) / 30, PARENTS)
        self.assertEqual(stats, {"samples": 0, "before": None, "after": None})
        np.testing.assert_array_equal(out, SOURCE[:2])

    def test_roundtrip_variations_and_guards(self):
        base = EditPlan(style="tired")
        plan = parse_command("refine full 80% free smooth plant", base, 4).plan
        self.assertEqual(EditPlan(**plan.to_dict()), plan)
        self.assertEqual(parse_command("new variation", plan, 4).plan.region, "full")
        self.assertEqual(parse_command("clear refinement", plan, 4).plan, base)
        with self.assertRaises(CommandError):
            validate_edit(plan, {"span": 4})
        for args in (
            "legs 80% overhead",
            "arms 90% free plant",
            "full 101% free",
            "nose 10% free",
        ):
            with self.assertRaises(CommandError):
                parse_command("refine " + args, base, 4)

    @unittest.skipUnless(
        os.getenv("WALKEDIT_TEST_TMED") == "1", "requires prepared TMED weights"
    )
    def test_motionfix_with_arm_and_stance_constraints(self):
        plan = EditPlan(
            motionfix="raise both arms above the head",
            region="full",
            reach="overhead",
            smooth=True,
            plant=True,
        )
        with TemporaryDirectory() as folder:
            result = render_sample(Path(folder), plan.to_dict())
            out = np.asarray(
                json.loads((Path(folder) / "joints.json").read_text())["edited"]
            )
            self.assertTrue((out[:, [9, 13], 1] > out[:, 5:6, 1]).all())
            self.assertLess(
                result["foot_drift"]["after"], result["foot_drift"]["before"]
            )
            np.testing.assert_allclose(lengths(out), lengths(SOURCE), atol=0.0002)
