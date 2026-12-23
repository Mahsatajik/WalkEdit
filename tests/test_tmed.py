"""Model-independent contracts and an opt-in real checkpoint smoke test."""

import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from walkedit import tmed
from walkedit.commands import parse_command
from walkedit.edits import CommandError, EditPlan
from walkedit.sample import SAMPLE, render_sample, sample_info
from walkedit.storage import SessionStore
from walkedit.tmed_pose import decode, encode
from walkedit.workspace import Workspace, validate_edit

DATA = json.loads(SAMPLE.read_text())
POSES = np.asarray(DATA["original"])
PARENTS = DATA["parents"]


class MotionFixTests(unittest.TestCase):
    def test_feature_roundtrip(self):
        features = encode(POSES)
        self.assertEqual(features.shape, (120, 207))
        np.testing.assert_allclose(decode(features, POSES, PARENTS), POSES, atol=1e-6)
        features[0, 0] = np.nan
        with self.assertRaises(ValueError):
            decode(features, POSES, PARENTS)

    def test_plan_and_guards(self):
        plan = parse_command(
            "MotionFix: Bend the knees", EditPlan(style="tired"), 4
        ).plan
        self.assertIsNone(plan.style)
        plan = parse_command("New variation", plan, 4).plan
        plan = parse_command("Set speed to 1.5x", plan, 4).plan
        self.assertEqual(
            (plan.motionfix, plan.seed, plan.speed), ("Bend the knees", 1, 1.5)
        )
        self.assertEqual(EditPlan(**plan.to_dict()), plan)
        for command in ("Clear style", "Walk confident", "Reset"):
            self.assertIsNone(parse_command(command, plan, 4).plan.motionfix)
        for prompt in ("", "a" * 241):
            with self.assertRaises(CommandError):
                parse_command("MotionFix: " + prompt, plan, 4)
        with (
            patch.object(tmed, "available", return_value=False),
            self.assertRaises(CommandError),
        ):
            validate_edit(plan, sample_info())
        with (
            patch.object(tmed, "available", return_value=True),
            self.assertRaises(CommandError),
        ):
            validate_edit(plan, {"span": 4})

    def test_retime_model_track(self):
        with (
            TemporaryDirectory() as folder,
            patch.object(tmed, "edit", return_value=POSES + 1) as model,
        ):
            out = Path(folder)
            result = render_sample(
                out, EditPlan(speed=2, motionfix="crouch", seed=5).to_dict()
            )
            tracks = json.loads((out / "joints.json").read_text())
            self.assertNotIn("contact", tracks)
            self.assertLess(result["edited_frames"], len(POSES))
            np.testing.assert_allclose(tracks["edited"][0], POSES[0] + 1)
            self.assertEqual(model.call_args.args[2:], ("crouch", 5))

    def test_failed_model_preserves_version(self):
        with (
            TemporaryDirectory() as folder,
            patch.object(tmed, "available", return_value=True),
            patch.object(tmed, "edit", side_effect=ValueError("Invalid prediction")),
        ):
            service = Workspace(
                SessionStore(folder), SAMPLE, None, "demo", sample_info(), None
            )
            before = service.new_session()
            service.message(before["id"], "MotionFix: crouch")
            service.close()
            after = service.status(before["id"])
            self.assertEqual(after["revision"], before["revision"])
            self.assertEqual(after["state"], "failed")

    @unittest.skipUnless(
        os.getenv("WALKEDIT_TEST_TMED") == "1", "requires prepared TMED weights"
    )
    def test_checkpoint_conditions_on_text(self):
        a, b = [
            tmed.edit(POSES, PARENTS, prompt, 0)
            for prompt in ("bend the knees", "raise both arms")
        ]
        self.assertTrue(np.isfinite([a, b]).all())
        self.assertGreater(np.abs(a - b).max(), 0.01)
        for track in (a, b):
            bones = track[:, 1:] - track[:, PARENTS[1:]]
            source = POSES[:, 1:] - POSES[:, PARENTS[1:]]
            np.testing.assert_allclose(
                np.linalg.norm(bones, axis=-1),
                np.linalg.norm(source, axis=-1),
                atol=1e-5,
            )
