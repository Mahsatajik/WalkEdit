"""Upload lifecycle with isolated fake fitting and rendering backends."""

import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import patch

try:
    from fastapi.testclient import TestClient
except ModuleNotFoundError:
    TestClient = None
else:
    from walkedit.api import create_app

MP4 = b"\x00\x00\x00\x18ftypisom"


@unittest.skipIf(TestClient is None, "Install requirements-test.txt")
class UploadTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.detector = self.root / "detector.task"
        self.model = self.root / "body.npz"
        self.detector.touch()
        self.model.touch()
        self.release = Event()
        self.release.set()
        self.calls = []
        self.client = self.connect()
        self.addCleanup(self.release.set)

    def connect(self):
        app = create_app(
            self.root / "missing.pt",
            self.model,
            self.root / "jobs",
            landmarker=self.detector,
            fitter=self.fit,
            renderer=self.render,
        )
        client = TestClient(app)
        client.__enter__()
        self.addCleanup(client.__exit__, None, None, None)
        return client

    def fit(self, video, detector, model, source, progress):
        progress("Fitting")
        self.release.wait(3)
        if video.read_bytes().endswith(b"bad"):
            raise ValueError("No person detected")
        source.write_bytes(video.read_bytes())
        return {"seconds": 2, "span": 59 / 30, "fps": 30, "frames": 60}

    def render(self, source, model, destination, plan):
        self.calls.append((source.read_bytes(), plan["speed"]))
        return {
            "edited_seconds": 2,
            "edited_frames": 60,
            "output_fps": 30,
            "source_times": [0, 1],
        }

    def upload(self, body=MP4, kind="video/mp4"):
        return self.client.post(
            "/api/videos", content=body, headers={"Content-Type": kind}
        )

    def wait(self, url):
        for _ in range(150):
            data = self.client.get(url).json()
            if data["state"] not in ("rendering", "reconstructing"):
                return data
            time.sleep(0.01)
        self.fail("Worker did not finish")

    def test_isolated_uploads_preview_edit_and_reopen(self):
        self.assertFalse(self.client.get("/api/health").json()["ready"])
        for suffix in (b"A", b"B"):
            response = self.upload(MP4 + suffix)
            self.assertEqual(response.status_code, 202)
            route = "/api/sessions/" + response.json()["id"]
            if suffix == b"A":
                first = route
            data = self.wait(route)
            self.assertEqual(data["state"], "ready")
            self.assertFalse(data["can_undo"])
        self.assertEqual(
            self.client.post(first + "/messages", json={"text": "2x"}).status_code, 200
        )
        self.assertTrue(self.wait(first)["can_undo"])
        self.assertEqual(
            self.calls, [(MP4 + b"A", 1), (MP4 + b"B", 1), (MP4 + b"A", 2)]
        )
        self.assertFalse(list(self.root.rglob("*.mp4")))
        self.assertEqual(self.connect().get(first).status_code, 200)
        self.model.write_bytes(b"changed")
        self.assertEqual(self.connect().get(first).status_code, 409)

    def test_input_limits(self):
        self.assertEqual(self.upload(kind="text/plain").status_code, 415)
        self.assertEqual(self.upload(b"invalid").status_code, 415)
        with patch("walkedit.api.MAX_BYTES", 10):
            self.assertEqual(self.upload().status_code, 413)
        self.assertFalse(list(self.root.rglob("*.mp4")))
        self.detector.unlink()
        self.assertEqual(self.upload().status_code, 409)

    def test_busy_and_failed_fit(self):
        self.release.clear()
        url = "/api/sessions/" + self.upload(MP4 + b"bad").json()["id"]
        self.assertEqual(self.upload().status_code, 409)
        self.release.set()
        self.assertEqual(self.wait(url)["state"], "failed")
        self.assertEqual(
            self.client.post(url + "/messages", json={"text": "2x"}).status_code, 409
        )
        self.assertFalse(self.calls)
        self.assertFalse(list(self.root.rglob("*.mp4")))


class DecoderTests(unittest.TestCase):
    def test_long_video_is_rejected(self):
        import subprocess

        import imageio_ffmpeg

        from walkedit.reconstruction import normalize

        with TemporaryDirectory() as folder:
            video = Path(folder) / "long.mp4"
            subprocess.run(
                [
                    imageio_ffmpeg.get_ffmpeg_exe(),
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "color=size=64x64:rate=30:duration=11",
                    "-c:v",
                    "libx264",
                    str(video),
                ],
                check=True,
            )
            with self.assertRaisesRegex(ValueError, "10 seconds"):
                normalize(video, video.with_name("clip.mp4"), subprocess.DEVNULL)
