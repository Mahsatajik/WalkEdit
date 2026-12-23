"""Service and array contracts without a web server, GPU or body model."""

import unittest
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import numpy as np
from scipy.spatial.transform import Rotation

from walkedit.edits import Command, EditPlan
from walkedit.storage import SessionStore
from walkedit.timing import resample_rotations
from walkedit.workspace import Conflict, Workspace


class ServiceTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.store = SessionStore(folder.name)
        self.render = Mock(
            return_value={"edited_frames": 30, "edited_seconds": 1, "output_fps": 30}
        )
        self.parser = Mock()
        self.service = Workspace(
            self.store,
            "motion.pt",
            "model.npz",
            "source",
            {"span": 2},
            self.render,
            self.parser,
        )
        self.addCleanup(self.service.close)
        self.session = self.service.new_session()["id"]

    def test_parser_can_be_replaced_without_http(self):
        self.parser.return_value = Command("edit", EditPlan(speed=2))
        self.service.message(self.session, "custom")
        self.service.close()
        self.parser.assert_called_once_with("custom", EditPlan(), 2)
        self.assertEqual(self.service.status(self.session)["plan"]["speed"], 2)

    def test_invalid_custom_plan_never_reaches_renderer(self):
        for plan in [EditPlan(speed=20), EditPlan(start=1), EditPlan(start=1, end=3)]:
            self.parser.return_value = Command("edit", plan)
            result = self.service.message(self.session, "custom")
            self.assertEqual(result["message"], "Command needs clarification")
        self.render.assert_not_called()

    def test_interrupted_render_recovers_without_changing_history(self):
        data = self.store.load(self.session)
        data["state"] = "rendering"
        self.store.save(data)
        result = self.service.status(self.session)
        self.assertEqual(result["state"], "failed")
        self.assertEqual(self.store.load(self.session)["versions"], data["versions"])
        self.assertEqual(self.store.load(self.session)["state"], "failed")

    def test_artifacts_check_source_identity(self):
        data = self.store.load(self.session)
        data["source_key"] = "different"
        self.store.save(data)
        with self.assertRaises(Conflict):
            self.service.artifact(self.session, "a" * 32, "edit.json")


class RotationTests(unittest.TestCase):
    def test_interpolation_crosses_180_degrees_on_short_arc(self):
        rotations = np.zeros((2, 2, 3))
        rotations[:, 0, 2] = np.deg2rad([170, -170])
        output = resample_rotations(rotations, [0, 1], [0, 0.5, 1])
        self.assertEqual(output.shape, (3, 2, 3))
        self.assertAlmostEqual(Rotation.from_rotvec(output[1, 0]).magnitude(), np.pi)
        np.testing.assert_allclose(output[:, 1], 0)
