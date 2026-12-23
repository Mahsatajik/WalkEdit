"""Atomic JSON session storage and render artifact lookup."""

import json
import re
from pathlib import Path


class MissingResource(Exception):
    pass


def write_json(path, data):
    temp = path.with_suffix(".next.json")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


class SessionStore:
    def __init__(self, output):
        self.root = Path(output)
        self.root.mkdir(parents=True, exist_ok=True)

    def create(self, data):
        path = self.root / data["id"]
        path.mkdir()
        write_json(path / "session.json", data)

    def load(self, session):
        return json.loads(
            (self.session_path(session) / "session.json").read_text(encoding="utf-8")
        )

    def save(self, data):
        write_json(self.session_path(data["id"]) / "session.json", data)

    def session_path(self, session):
        if not re.fullmatch("[a-f0-9]{32}", session):
            raise MissingResource("Session not found.")
        path = self.root / session
        if not (path / "session.json").is_file():
            raise MissingResource("Session not found.")
        return path

    def artifact(self, session: str, revision: str, filename: str):
        path = self.session_path(session)
        if not re.fullmatch("[a-f0-9]{32}", revision) or filename not in {
            "comparison.mp4",
            "edited.pt",
            "edit.json",
            "joints.json",
        }:
            raise MissingResource("Artifact not found.")
        file = path / revision / filename
        if not file.is_file():
            raise MissingResource("Artifact not ready.")
        return file
