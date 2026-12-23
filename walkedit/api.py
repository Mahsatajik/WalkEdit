"""HTTP routes and assembly for the local workspace."""

import hashlib
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from .commands import parse_command
from .motion import motion_info
from .rendering import subprocess_render
from .storage import MissingResource, SessionStore
from .workspace import Conflict, Workspace

ROOT = Path(__file__).resolve().parents[1]


class Message(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1, max_length=500)


def create_app(
    motion_path=None,
    body_model=None,
    output_root=None,
    renderer=None,
    source_info=None,
    *,
    parser=parse_command,
):
    source = Path(
        motion_path or os.getenv("WALKEDIT_MOTION", ROOT / "outputs/walk-original.pt")
    ).resolve()
    model = Path(
        body_model or os.getenv("WALKEDIT_BODY_MODEL", ROOT / "data/SMPLX_NEUTRAL.npz")
    ).resolve()
    output = Path(output_root or ROOT / "outputs/chat").resolve()
    render = renderer or subprocess_render
    info = source_info
    setup_error = None
    if not source.is_file() or not model.is_file():
        setup_error = "Motion or SMPL-X body model missing. Follow the Chat workspace setup in the README."
    elif info is None:
        try:
            info = motion_info(source)
        except Exception as error:  # noqa: BLE001 - Report loader failures in health.
            setup_error = "Could not read the trusted motion: " + str(error)
    source_key = None
    if setup_error is None:
        digest = hashlib.sha256()
        for asset in (source, model):
            with asset.open("rb") as stream:
                while block := stream.read(1024 * 1024):
                    digest.update(block)
        source_key = digest.hexdigest()

    store = SessionStore(output)
    workspace = Workspace(store, source, model, source_key, info, render, parser)

    @asynccontextmanager
    async def lifespan(app):
        try:
            yield
        finally:
            workspace.close()

    app = FastAPI(title="WalkEdit Chat", lifespan=lifespan)
    app.mount("/static", StaticFiles(directory=ROOT / "web"), name="static")

    @app.exception_handler(MissingResource)
    async def missing(request, error):
        return JSONResponse({"detail": str(error)}, status_code=404)

    @app.exception_handler(Conflict)
    async def conflict(request, error):
        return JSONResponse({"detail": str(error)}, status_code=409)

    @app.get("/")
    def home():
        return FileResponse(ROOT / "web/index.html")

    @app.get("/api/health")
    def health():
        reference = (
            source == (ROOT / "outputs/walk-original.pt").resolve()
            and (ROOT / "docs/assets/smplx-comparison.mp4").is_file()
        )
        return {
            "ready": setup_error is None,
            "error": setup_error,
            "source": info,
            "parser": "local English commands" if parser is parse_command else "custom",
            "source_name": source.name,
            "reference_available": reference,
        }

    @app.get("/reference.mp4")
    def reference():
        if not health()["reference_available"]:
            raise HTTPException(404, "Reference preview not available for this source.")
        return FileResponse(ROOT / "docs/assets/smplx-comparison.mp4")

    @app.post("/api/sessions", status_code=201)
    def new_session():
        if setup_error:
            raise HTTPException(409, setup_error)
        return workspace.new_session()

    @app.get("/api/sessions/{session}")
    def status(session: str):
        return workspace.status(session)

    @app.post("/api/sessions/{session}/messages")
    def message(session: str, request: Message):
        return workspace.message(session, request.text)

    @app.get("/api/sessions/{session}/renders/{revision}/{filename}")
    def artifact(session: str, revision: str, filename: str, download: bool = False):
        file = workspace.artifact(session, revision, filename)
        return FileResponse(file, filename=filename if download else None)

    return app
