"""Model contracts and API checks with no provider credentials or network."""

import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from unittest.mock import Mock, patch

try:
    import httpx
    from fastapi.testclient import TestClient
except ModuleNotFoundError:
    raise unittest.SkipTest("Install requirements-test.txt for language model checks")

from walkedit.api import create_app
from walkedit.edits import Command, CommandError, EditPlan
from walkedit.llm import LanguageModel

BASE = {
    "action": "percent",
    "value": -20,
    "scope": "keep",
    "start": None,
    "end": None,
    "transition": None,
}


def reply(intent):
    return httpx.Response(
        200,
        json={
            "choices": [
                {"finish_reason": "stop", "message": {"content": json.dumps(intent)}}
            ]
        },
    )


class ModelTests(unittest.TestCase):
    def test_local_keeps_interval_and_never_uses_cloud_secret(self):
        def respond(request):
            self.assertEqual(request.url.host, "127.0.0.1")
            self.assertNotIn("authorization", request.headers)
            self.assertEqual(
                set(json.loads(json.loads(request.content)["messages"][1]["content"])),
                {"request", "current", "span"},
            )
            return reply(BASE)

        model = LanguageModel(
            "local", "local", "test-key", transport=httpx.MockTransport(respond)
        )
        self.assertEqual(
            model("آهسته‌تر", EditPlan(2, 0, 1, 0.1), 2).plan, EditPlan(1.6, 0, 1, 0.1)
        )

    def test_cloud_structured_output(self):
        def respond(request):
            self.assertEqual(request.url.host, "api.openai.com")
            self.assertEqual(request.headers["Authorization"], "Bearer test-key")
            body = json.loads(request.content)
            self.assertFalse(body["store"])
            self.assertTrue(body["response_format"]["json_schema"]["strict"])
            return reply(
                BASE
                | {
                    "action": "set",
                    "value": 0.5,
                    "scope": "interval",
                    "start": 0,
                    "end": 1,
                }
            )

        model = LanguageModel(
            "openai", "test", "test-key", transport=httpx.MockTransport(respond)
        )
        self.assertEqual(
            model("First second at half speed", EditPlan(), 2).plan, EditPlan(0.5, 0, 1)
        )

    def test_invalid_responses_are_rejected(self):
        for changes in [
            {"action": "clarify"},
            {"action": "execute"},
            {"extra": True},
            {"value": True},
            {"value": "2"},
            {"value": -100},
            {"scope": "interval", "start": 0, "end": 5},
            {"transition": -1},
            {"action": "undo"},
        ]:
            with self.subTest(changes=changes), self.assertRaises(CommandError):
                LanguageModel(
                    "local",
                    "test",
                    transport=httpx.MockTransport(
                        lambda req, params=changes: reply(BASE | params)
                    ),
                )("change timing", EditPlan(), 2)

    def test_style_suggestion_preserves_timing(self):
        model = LanguageModel(
            "local",
            "local",
            transport=httpx.MockTransport(
                lambda request: reply(BASE | {"action": "energetic", "value": 70})
            ),
        )
        plan = model("More energy", EditPlan(1.5, 0, 1), 2).plan
        self.assertEqual(plan, EditPlan(1.5, 0, 1, style="energetic", strength=70))

    def test_unavailable_or_malformed_provider(self):
        def timeout(request):
            raise httpx.ReadTimeout("sensitive provider details")

        for handler in [
            timeout,
            lambda req: httpx.Response(401, text="secret"),
            lambda req: httpx.Response(200, json={"choices": []}),
        ]:
            with self.assertRaises(CommandError) as raised:
                LanguageModel("local", "test", transport=httpx.MockTransport(handler))(
                    "change timing", EditPlan(), 2
                )
            self.assertNotIn("secret", str(raised.exception))
            self.assertNotIn("sensitive", str(raised.exception))

    def test_off_by_default(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": "unused"}, clear=True):
            self.assertIsNone(LanguageModel.configured())
        with self.assertRaises(ValueError):
            LanguageModel("openai", "test")

    def test_known_unsupported_request_skips_inference(self):
        handler = Mock()
        with self.assertRaises(CommandError):
            LanguageModel("local", "test", transport=httpx.MockTransport(handler))(
                "Make it jump", EditPlan(), 2
            )
        handler.assert_not_called()


class SuggestionTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        source = root / "source.pt"
        source.touch()
        self.renderer = Mock(
            return_value={"edited_seconds": 1, "edited_frames": 30, "output_fps": 30}
        )
        self.model = Mock(provider="local", return_value=Command("edit", EditPlan(2)))
        app = create_app(
            source,
            source,
            root / "jobs",
            renderer=self.renderer,
            source_info={"span": 2},
            language_model=self.model,
        )
        self.client = TestClient(app)
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)
        self.route = "/api/sessions/" + self.client.post("/api/sessions").json()["id"]

    def suggest(self):
        return self.client.post(
            self.route + "/suggestions", json={"text": "twice as fast"}
        )

    def test_preview_and_single_use(self):
        draft = self.suggest().json()
        self.renderer.assert_not_called()
        self.assertEqual(self.client.get(self.route).json()["plan"]["speed"], 1)
        route = self.route + "/suggestions/" + draft["id"] + "/apply"
        self.assertEqual(self.client.post(route).status_code, 200)
        self.assertEqual(self.client.post(route).status_code, 409)
        self.model.assert_called_once()

    def test_local_command_invalidates_proposal(self):
        token = self.suggest().json()["id"]
        self.client.post(self.route + "/messages", json={"text": "undo"})
        self.assertEqual(
            self.client.post(
                self.route + "/suggestions/" + token + "/apply"
            ).status_code,
            409,
        )
        self.renderer.assert_not_called()
        self.model.assert_called_once()

    def test_late_reply_discarded_without_blocking_local_edits(self):
        entered, release = Event(), Event()

        def infer(*args):
            entered.set()
            release.wait(5)
            return Command("edit", EditPlan(2))

        self.model.side_effect = infer
        replies = []
        worker = Thread(target=lambda: replies.append(self.suggest()))
        worker.start()
        try:
            self.assertTrue(entered.wait(2))
            self.assertEqual(
                self.client.post(
                    self.route + "/messages", json={"text": "undo"}
                ).status_code,
                200,
            )
        finally:
            release.set()
            worker.join(5)
        self.assertEqual(replies[0].status_code, 409)
        self.renderer.assert_not_called()


class DemoTests(unittest.TestCase):
    def test_skeleton_preview_and_undo_without_model_assets(self):
        import time

        model = Mock(provider="local", return_value=Command("edit", EditPlan(2)))
        with (
            TemporaryDirectory() as tmp,
            TestClient(
                create_app(output_root=tmp, language_model=model, demo=True)
            ) as client,
        ):
            start = client.post("/api/sessions").json()
            self.assertTrue(start["result"]["sample"])
            url = "/api/sessions/" + start["id"]
            body = client.post(
                url + "/suggestions", json={"text": "Double the pace"}
            ).json()
            self.assertEqual(client.get(url).json()["revision"], start["revision"])
            client.post(url + "/suggestions/" + body["id"] + "/apply")
            for _ in range(100):
                current = client.get(url).json()
                if current["state"] != "rendering":
                    break
                time.sleep(0.02)
            self.assertEqual(current["state"], "ready")
            tracks = client.get(
                url + "/renders/" + current["revision"] + "/joints.json"
            ).json()
            self.assertEqual(len(tracks["edited"]), 60)
            self.assertEqual(len(tracks["original"]), 120)
            undo = client.post(url + "/messages", json={"text": "undo"}).json()
            self.assertEqual(undo["revision"], start["revision"])
            model.assert_called_once()

    def test_disabled_provider_rejects_suggestions(self):
        with (
            patch.dict(os.environ, {"WALKEDIT_LLM": "off"}),
            TemporaryDirectory() as tmp,
            TestClient(create_app(output_root=tmp, demo=True)) as client,
        ):
            self.assertIsNone(client.get("/api/health").json()["llm"])
            session = client.post("/api/sessions").json()["id"]
            result = client.post(
                f"/api/sessions/{session}/suggestions", json={"text": "hello"}
            )
            self.assertEqual(result.status_code, 409)
