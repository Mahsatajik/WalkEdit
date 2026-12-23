"""Interactive joint edits use the same timeline and undo history as chat."""

import json
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from walkedit.edits import CommandError, EditPlan
from walkedit.keyframes import apply_keys
from walkedit.sample import SAMPLE, render_sample
from walkedit.workspace import validate_edit

DATA = json.loads(SAMPLE.read_text())
BASE = np.array(DATA["original"])
TIMES = np.arange(len(BASE)) / 30
LAYER = {
    "start": 500,
    "end": 2500,
    "keys": [[13, 1000, 10, 35, 0], [13, 2000, 0, 50, 5], [20, 1500, 5, 15, 0]],
}


class KeyTests(unittest.TestCase):
    def test_interval_masks_and_lengths(self):
        track = apply_keys(BASE, TIMES, LAYER)
        np.testing.assert_array_equal(track[:16], BASE[:16])
        np.testing.assert_array_equal(track[75:], BASE[75:])
        rest = np.delete(np.arange(22), [12, 13, 19, 20, 21])
        np.testing.assert_array_equal(track[:, rest], BASE[:, rest])
        self.assertGreater(abs(track[:, 13] - BASE[:, 13]).max(), 0.1)
        self.assertGreater(abs(track[:, 20] - BASE[:, 20]).max(), 0.05)
        np.testing.assert_allclose(
            track[:, 21] - track[:, 20], BASE[:, 21] - BASE[:, 20]
        )

        def bones(data):
            return np.linalg.norm(data[:, 1:] - data[:, DATA["parents"][1:]], axis=2)

        np.testing.assert_allclose(bones(track), bones(BASE), atol=1e-8)

    def test_eased_target_and_reach_limit(self):
        pose = BASE[:1].repeat(5, axis=0)
        pose[:, 7:10] = [[0, 0, 0], [0.5, 0, 0], [0.5, 0.5, 0]]
        layer = dict(LAYER, start=0, end=2000, keys=[[9, 1000, 0, -20, 0]])
        out = apply_keys(pose, np.arange(5) / 2, layer)
        np.testing.assert_allclose(out[:, 9, 1], [0.5, 0.4, 0.3, 0.4, 0.5])
        layer["keys"] = [[9, 1000, 100, 100, 0]]
        out = apply_keys(pose, np.arange(5) / 2, layer)
        self.assertAlmostEqual(np.linalg.norm(out[2, 9]), 1)

    def test_keys_follow_source_time_and_preserve_unkeyed_export(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            for speed in [1, 2]:
                render_sample(path, EditPlan(speed=speed, keyframes=LAYER).to_dict())
                data = json.loads((path / "joints.json").read_text())
                np.testing.assert_allclose(data["before_keys"], BASE[::speed])
                if speed == 1:
                    normal = np.array(data["edited"])
                else:
                    np.testing.assert_array_equal(data["edited"], normal[::2])

    def test_invalid_key_data(self):
        for keys in (
            [],
            [[13, 1000, 1, 1, 1]] * 2,
            [[9, 1000, True, 0, 0]],
            [[20, 1500, 0, 101, 0]],
            [[21, 1000, 0, 1, 1]],
            [[9, 499, 0, 0, 0]],
            [[9, 500, 0, 0, 0]],
            [[9, 2500, 0, 0, 0]],
        ):
            with self.assertRaises(CommandError):
                EditPlan(keyframes=dict(LAYER, keys=keys)).validate(4)
        with self.assertRaises(CommandError):
            validate_edit(EditPlan(keyframes=LAYER), {"span": 4})
        with self.assertRaises(CommandError):
            EditPlan(keyframes=LAYER, region="full", plant=True).validate(4)

    def test_api_save_stale_revision_clear_undo(self):
        from fastapi.testclient import TestClient

        from walkedit.api import create_app

        with (
            TemporaryDirectory() as tmp,
            TestClient(create_app(output_root=Path(tmp), demo=True)) as client,
        ):
            start = client.post("/api/sessions").json()
            url = "/api/sessions/" + start["id"]

            def save(version, layer):
                return client.post(
                    url + "/keyframes",
                    json={"revision": version["revision"], "layer": layer},
                )

            def ready():
                for _ in range(150):
                    state = client.get(url).json()
                    if state["state"] != "rendering":
                        self.assertEqual(state["state"], "ready")
                        return state
                    time.sleep(0.02)
                self.fail("Worker did not complete")

            self.assertEqual(save(start, {}).status_code, 422)
            self.assertEqual(save(start, LAYER).status_code, 200)
            result = ready()
            self.assertEqual(result["plan"]["keyframes"], LAYER)
            self.assertEqual(save(start, None).status_code, 409)
            self.assertEqual(save(result, None).status_code, 200)
            self.assertNotIn("keyframes", ready()["plan"])
            client.post(url + "/messages", json={"text": "Undo"})
            self.assertEqual(ready()["revision"], result["revision"])
