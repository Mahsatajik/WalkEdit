"""HTTP routes and assembly for the local workspace."""

import os
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from . import tmed
from .commands import parse_command
from .edits import CommandError
from .llm import LanguageModel
from .motion import motion_info
from .reconstruction import MAX_BYTES, fingerprint, reconstruct
from .rendering import subprocess_render
from .sample import SAMPLE, sample_info
from .storage import MissingResource, SessionStore
from .workspace import Conflict, Workspace

ROOT = Path(__file__).resolve().parents[1]


class KeyframeEdit(BaseModel):
    model_config = ConfigDict(extra="forbid")
    revision: str = Field(pattern=r"^[a-f0-9]{32}$")
    layer: dict | None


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
    landmarker=None,
    fitter=reconstruct,
    language_model=None,
    demo=False,
):
    llm = language_model or LanguageModel.configured()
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
    if demo:
        source, info = SAMPLE, sample_info()
    elif not source.is_file() or not model.is_file():
        setup_error = "Motion or SMPL-X body model missing. Follow the Chat workspace setup in the README."
    elif info is None:
        try:
            info = motion_info(source)
        except Exception as error:  # noqa: BLE001 - Report loader failures in health.
            setup_error = "Could not read the trusted motion: " + str(error)
    source_key = None
    if setup_error is None:
        source_key = fingerprint(source) if demo else fingerprint(source, model)

    detector = Path(
        landmarker
        or os.getenv("WALKEDIT_LANDMARKER", ROOT / "data/pose_landmarker_heavy.task")
    ).resolve()

    def upload_error():
        missing = [asset.name for asset in (model, detector) if not asset.is_file()]
        return "Missing model files: " + ", ".join(missing) if missing else None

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
            "motionfix": demo and tmed.available(),
            "llm": llm.provider if llm else None,
            "upload_error": upload_error(),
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

    @app.post("/api/videos", status_code=202)
    async def upload(request: Request):
        if request.headers.get("content-type", "").split(";")[0].lower() != "video/mp4":
            raise HTTPException(415, "Choose an MP4 video.")
        if upload_error():
            raise HTTPException(409, upload_error())
        if workspace.active:
            raise Conflict("Wait for the current job to finish.")
        path = output / (uuid4().hex + ".mp4")
        submitted = False
        try:
            size = 0
            with path.open("xb") as file:
                async for chunk in request.stream():
                    size += len(chunk)
                    if size > MAX_BYTES:
                        raise HTTPException(413, "Choose a video up to 50 MiB.")
                    file.write(chunk)
            with path.open("rb") as file:
                header = file.read(12)
            if len(header) < 12 or header[4:8] != b"ftyp":
                raise HTTPException(415, "Invalid MP4 header.")
            result = workspace.start_upload(path, detector, fitter)
            submitted = True
            return result
        finally:
            if not submitted:
                path.unlink(missing_ok=True)

    @app.post("/api/sessions", status_code=201)
    def new_session():
        if setup_error:
            raise HTTPException(409, setup_error)
        return workspace.new_session()

    @app.get("/api/sessions/{session}")
    def status(session: str):
        return workspace.status(session)

    @app.post("/api/sessions/{session}/suggestions")
    def suggest(session: str, request: Message):
        if not llm:
            raise HTTPException(409, "Language model suggestions are disabled.")
        try:
            return workspace.suggest(session, request.text, llm)
        except CommandError as error:
            raise HTTPException(422, str(error)) from error

    @app.post("/api/sessions/{session}/suggestions/{token}/apply")
    def apply(session: str, token: str):
        if not llm:
            raise HTTPException(409, "Language model suggestions are disabled.")
        return workspace.apply_suggestion(session, token)

    @app.post("/api/sessions/{session}/keyframes")
    def keyframes(session: str, request: KeyframeEdit):
        try:
            return workspace.keyframes(session, request.revision, request.layer)
        except CommandError as error:
            raise HTTPException(422, str(error)) from error

    @app.post("/api/sessions/{session}/messages")
    def message(session: str, request: Message):
        return workspace.message(session, request.text)

    @app.get("/api/sessions/{session}/renders/{revision}/{filename}")
    def artifact(session: str, revision: str, filename: str, download: bool = False):
        file = workspace.artifact(session, revision, filename)
        return FileResponse(file, filename=filename if download else None)

    return app
