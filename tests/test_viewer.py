"""Viewer export and artifact contracts without licensed assets."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from walkedit.storage import MissingResource, SessionStore
from walkedit.viewer import write_tracks


class TrackTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.store = SessionStore(temp.name)
        self.session = "a" * 32
        self.store.create({"id": self.session})
        self.revision = "b" * 32
        folder = self.store.session_path(self.session) / self.revision
        folder.mkdir()
        self.path = folder / "joints.json"
        self.frames = np.arange(18).reshape(3, 2, 3) / 100

    def test_independent_lengths_and_scoped_access(self):
        write_tracks(self.path, self.frames, self.frames[:2], [-1, 0], 30, head=1)
        path = self.store.artifact(self.session, self.revision, "joints.json")
        data = json.loads(path.read_text())
        self.assertEqual(data["fps"], 30)
        self.assertEqual(data["original"], self.frames.tolist())
        self.assertEqual(data["edited"], self.frames[:2].tolist())
        with self.assertRaises(MissingResource):
            self.store.artifact("c" * 32, self.revision, "joints.json")

    def test_invalid_tracks_never_publish(self):
        for track, parents in [
            (self.frames[:0], [-1, 0]),
            (self.frames, [-1, 1]),
            (self.frames[:, :, :2], [-1, 0]),
            (np.full_like(self.frames, np.nan), [-1, 0]),
        ]:
            with self.assertRaises(ValueError):
                write_tracks(self.path, track, self.frames, parents, 30, head=1)
        self.assertFalse(self.path.exists())

    def test_sample(self):
        path = Path(__file__).resolve().parents[1] / "web/walk-demo.json"
        data = json.loads(path.read_text())
        self.assertEqual(np.shape(data["original"]), (120, 22, 3))
        self.assertEqual(np.shape(data["edited"]), (80, 22, 3))
        self.assertEqual(data["original"][30], data["edited"][20])
