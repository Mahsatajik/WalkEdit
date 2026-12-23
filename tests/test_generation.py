"""Model-free checks for the sample's gait-conditioned upper body."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from walkedit.commands import parse_command
from walkedit.edits import STYLES, CommandError, EditPlan
from walkedit.generation import generate
from walkedit.sample import SAMPLE, render_sample
from walkedit.storage import SessionStore
from walkedit.workspace import Workspace


class MotionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sample = json.loads(SAMPLE.read_text())
        cls.poses = np.asarray(sample["original"])
        cls.parents = sample["parents"][1:]

    def lengths(self, track):
        return np.linalg.norm(track[:, 1:] - track[:, self.parents], axis=-1)

    def test_bones_and_foot_trajectories(self):
        for style in STYLES:
            for amount in (0.25, 0.5, 1):
                with self.subTest(style=style, amount=amount):
                    out = generate(self.poses, 30, style, amount, 7)
                    np.testing.assert_array_equal(out[:, 14:], self.poses[:, 14:])
                    np.testing.assert_array_equal(out[:, :2], self.poses[:, :2])
                    np.testing.assert_allclose(
                        self.lengths(out), self.lengths(self.poses), atol=1e-10
                    )
                    self.assertGreater(np.linalg.norm(out - self.poses), 0.1)

    def test_seed_controls_variation(self):
        a, b, c = [generate(self.poses, 30, "tired", 1, seed) for seed in (0, 0, 1)]
        np.testing.assert_array_equal(a, b)
        self.assertGreater(np.abs(a[:, 9] - c[:, 9]).max(), 0.005)
        np.testing.assert_array_equal(
            generate(self.poses, 30, "confident", 0, 1), self.poses
        )

    def test_timing_and_style_compose(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            data = []
            for style in (None, "energetic"):
                plan = EditPlan(1.35, 0.2, 2.4, 0.15, style)
                render_sample(path, plan.to_dict())
                data.append(
                    np.asarray(json.loads((path / "joints.json").read_text())["edited"])
                )
            np.testing.assert_array_equal(data[0][:, 14:], data[1][:, 14:])
            np.testing.assert_allclose(
                self.lengths(data[0]), self.lengths(data[1]), atol=0.00035
            )

    def test_command_sequence(self):
        plan = EditPlan(1.5)
        for text in (
            "Style tired at 65% seed 9",
            "New variation",
            "Make it 20% slower",
        ):
            plan = parse_command(text, plan, 4).plan
        self.assertAlmostEqual(plan.speed, 1.2)
        self.assertEqual((plan.style, plan.strength, plan.seed), ("tired", 65, 10))
        self.assertIsNone(parse_command("Clear style", plan, 4).plan.style)
        self.assertEqual(parse_command("Reset", plan, 4).plan, EditPlan())

    def test_invalid_styles_and_strengths(self):
        for text in (
            "Style tired at 0%",
            "Style tired at 101%",
            "New variation",
            "Don't walk tired",
            "Walk confident and energetic",
        ):
            with self.assertRaises(CommandError):
                parse_command(text, EditPlan(), 4)

    def test_non_sample_renderer_does_not_receive_style(self):
        with TemporaryDirectory() as tmp:
            service = Workspace(
                SessionStore(tmp), "source", "model", "key", {"span": 4}, None
            )
            try:
                session = service.new_session()
                state = service.message(session["id"], "Walk tired")
                self.assertEqual(state["message"], "Command needs clarification")
                self.assertIsNone(state["revision"])
            finally:
                service.close()
