"""Single-worker editing service with persistent undo history."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import RLock
from uuid import uuid4

from . import tmed
from .commands import parse_command
from .edits import Command, CommandError, EditPlan
from .reconstruction import fingerprint
from .sample import render_sample


def validate_edit(plan, info):
    if (plan.region is not None or plan.keyframes is not None) and not info.get(
        "sample"
    ):
        raise CommandError(
            "Motion refinement requires the ACCAD demo. Start with --demo."
        )
    if plan.motionfix is not None and (not info.get("sample") or not tmed.available()):
        raise CommandError(
            "MotionFix requires --demo and local weights. Run python scripts/prepare_tmed.py first."
        )
    if plan.style and not info.get("sample"):
        raise CommandError("Walking styles require the ACCAD demo. Start with --demo.")
    return plan.validate(info["span"])


class Conflict(Exception):
    pass


WELCOME = "Tell me how to retime your motion. Try: Set speed to 1.5x. I edit the 3D motion and render both versions from the same camera."


def append(data, role, text):
    data["messages"].append({"role": role, "text": text})


class Workspace:
    def __init__(
        self, store, source, model, source_key, info, render, parser=parse_command
    ):
        self.store = store
        self.source = source
        self.model = model
        self.source_key = source_key
        self.info = info
        self.render = render
        self.parser = parser
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.lock = RLock()
        self.active = set()
        self.verified = set()

    def close(self):
        self.pool.shutdown(wait=True)

    def read(self, session):
        data = self.store.load(session)
        if data.get("uploaded"):
            source = self.store.session_path(session) / "original.pt"
            if data.get("source") and session not in self.verified:
                if (
                    not source.is_file()
                    or not self.model.is_file()
                    or fingerprint(source, self.model) != data["source_key"]
                ):
                    raise Conflict(
                        "The reconstructed motion or body model has changed."
                    )
                self.verified.add(session)
        elif data.get("source_key") != self.source_key:
            raise Conflict(
                "This session belongs to another motion or body model. Start a new session.",
            )
        if (
            data["state"] in ("rendering", "reconstructing")
            and session not in self.active
        ):
            data.update(
                state="failed",
                message="Processing was interrupted. Retry the edit or upload the clip again.",
            )
            self.store.save(data)
        return data

    def public(self, data):
        current = data["versions"][data["cursor"]]
        return {key: data[key] for key in ("id", "state", "message", "messages")} | {
            "plan": current["plan"],
            "result": current.get("result"),
            "revision": current.get("revision"),
            "can_undo": data["cursor"] > 0,
            "source": data.get("source", self.info),
            "uploaded": data.get("uploaded", False),
        }

    def perform(self, session, revision, plan, undo_target):
        try:
            destination = self.store.session_path(session) / revision
            data = self.store.load(session)
            if data.get("source", self.info).get("sample"):
                result = render_sample(destination, plan.to_dict())
            else:
                source = (
                    destination.parent / "original.pt"
                    if data.get("uploaded")
                    else self.source
                )
                result = self.render(source, self.model, destination, plan.to_dict())
            with self.lock:
                data = self.read(session)
                version = {
                    "plan": plan.to_dict(),
                    "result": result,
                    "revision": revision,
                }
                if undo_target is None:
                    data["versions"] = data["versions"][: data["cursor"] + 1] + [
                        version
                    ]
                    data["cursor"] += 1
                else:
                    data["versions"][undo_target] = version
                    data["cursor"] = undo_target
                data.update(state="ready", message="Render ready")
                append(
                    data,
                    "assistant",
                    f"Rendered {plan.describe()}. Edited motion: {result['edited_seconds']:.2f}s ({result['edited_frames']} frames at {result['output_fps']:g} FPS). The comparison holds the shorter motion's final pose.",
                )
                self.store.save(data)
                self.active.discard(session)
        except Exception as error:  # noqa: BLE001 - Preserve history on worker failures.
            with self.lock:
                try:
                    self.record_failure(session, error)
                finally:
                    self.active.discard(session)

    def record_failure(self, session, error):
        data = self.read(session)
        data.update(state="failed", message=str(error))
        append(
            data,
            "assistant",
            "The render did not finish. Your previous successful edit is unchanged. "
            + str(error),
        )
        self.store.save(data)

    def start_upload(self, video, detector, fitter):
        with self.lock:
            if self.active:
                raise Conflict("Wait for the current job to finish.")
            result = self.new_session(uploaded=True)
            session = result["id"]
            self.active.add(session)
            self.pool.submit(self.fit_video, session, video, detector, fitter)
            return result

    def fit_video(self, session, video, detector, fitter):
        def progress(message):
            with self.lock:
                data = self.store.load(session)
                data["message"] = message
                self.store.save(data)

        try:
            folder = self.store.session_path(session)
            source = folder / "original.pt"
            try:
                info = fitter(video, detector, self.model, source, progress)
            finally:
                video.unlink(missing_ok=True)
            key = fingerprint(source, self.model)
            revision = uuid4().hex
            (folder / revision).mkdir()
            with self.lock:
                data = self.store.load(session)
                data.update(
                    source=info,
                    source_key=key,
                    state="rendering",
                    message="Rendering the reconstructed motion…",
                )
                self.store.save(data)
                self.verified.add(session)
        except Exception as error:  # noqa: BLE001 - Release the worker after a failed fit.
            with self.lock:
                try:
                    data = self.store.load(session)
                    data.update(state="failed", message=str(error))
                    self.store.save(data)
                finally:
                    self.active.discard(session)
            return
        self.perform(session, revision, EditPlan(), 0)

    def new_session(self, uploaded=False):
        session = uuid4().hex
        data = {
            "id": session,
            "source_key": self.source_key,
            "state": "ready",
            "message": "Ready to edit",
            "cursor": 0,
            "versions": [{"plan": EditPlan().to_dict()}],
            "messages": [{"role": "assistant", "text": WELCOME}],
        }
        if uploaded:
            data.update(
                uploaded=True,
                source=None,
                source_key=None,
                state="reconstructing",
                message="Checking video and preparing frames…",
            )
        self.store.create(data)
        if not uploaded and self.info and self.info.get("sample"):
            revision = uuid4().hex
            destination = self.store.session_path(session) / revision
            destination.mkdir()
            version = data["versions"][0]
            version.update(
                revision=revision, result=render_sample(destination, version["plan"])
            )
            self.store.save(data)
        return self.public(data)

    def artifact(self, session, revision, filename):
        with self.lock:
            self.read(session)
            return self.store.artifact(session, revision, filename)

    def status(self, session):
        with self.lock:
            return self.public(self.read(session))

    def suggest(self, session, text, interpreter):
        """Keep inference outside the worker lock and discard stale replies."""
        with self.lock:
            snapshot = self.read(session)
            info = snapshot.get("source", self.info)
            if self.active or not info:
                raise Conflict("Wait for a motion to be ready.")
            version = snapshot["versions"][snapshot["cursor"]]
        command = interpreter(text, EditPlan(**version["plan"]), info["span"])
        if command.action == "undo":
            if not snapshot["cursor"]:
                raise CommandError("There is no previous edit to restore.")
            target = EditPlan(**snapshot["versions"][snapshot["cursor"] - 1]["plan"])
            description = "Undo and restore " + target.describe()
        else:
            description = validate_edit(command.plan, info).describe()
            target = command.plan
        with self.lock:
            data = self.read(session)
            if self.active or data != snapshot:
                raise Conflict("The session changed. Request a fresh suggestion.")
            token = uuid4().hex
            data["proposal"] = {
                "id": token,
                "text": text,
                "action": command.action,
                "plan": target.to_dict(),
            }
            self.store.save(data)
            return {"id": token, "description": description, "plan": target.to_dict()}

    def keyframes(self, session, revision, layer):
        with self.lock:
            data = self.read(session)
            version = data["versions"][data["cursor"]]
            if (
                not (data.get("source", self.info) or {}).get("sample")
                or version.get("revision") != revision
            ):
                raise Conflict(
                    "Reload the current demo revision before editing joints."
                )
            plan = replace(EditPlan(**version["plan"]), keyframes=layer)
            validate_edit(plan, data.get("source", self.info))
            return self.message(
                session,
                "Apply joint keys" if layer else "Clear joint keys",
                approved=Command("edit", plan),
            )

    def apply_suggestion(self, session, token):
        with self.lock:
            proposal = self.read(session).get("proposal")
            if not proposal or token != proposal["id"]:
                raise Conflict("Suggestion expired. Request a new one.")
            command = Command(proposal["action"], EditPlan(**proposal["plan"]))
            return self.message(session, proposal["text"], approved=command)

    def message(self, session, text, *, approved=None):
        with self.lock:
            data = self.read(session)
            if self.active:
                raise Conflict(
                    "A motion is rendering. Wait for it to finish before sending another edit.",
                )
            info = data.get("source", self.info)
            if not info:
                raise Conflict("Upload a new video to reconstruct the motion.")
            plan = EditPlan(**data["versions"][data["cursor"]]["plan"])
            data.pop("proposal", None)
            append(data, "user", text)
            try:
                command = approved or self.parser(text, plan, info["span"])
                if command.action != "undo":
                    if command.action != "edit" or not isinstance(
                        command.plan, EditPlan
                    ):
                        raise CommandError("Expected a timing edit or undo.")
                    validate_edit(command.plan, info)
            except CommandError as error:
                append(data, "assistant", str(error))
                data.update(state="ready", message="Command needs clarification")
                self.store.save(data)
                return self.public(data)
            undo_target = None
            if command.action == "undo":
                if data["cursor"] == 0:
                    append(data, "assistant", "You are already at the original timing.")
                    self.store.save(data)
                    return self.public(data)
                undo_target = data["cursor"] - 1
                target = data["versions"][undo_target]
                if target.get("result"):
                    data.update(
                        cursor=undo_target,
                        state="ready",
                        message="Previous edit restored",
                    )
                    append(
                        data,
                        "assistant",
                        "Restored " + EditPlan(**target["plan"]).describe() + ".",
                    )
                    self.store.save(data)
                    return self.public(data)
                plan = EditPlan(**target["plan"])
            else:
                plan = command.plan
            revision = uuid4().hex
            (self.store.session_path(session) / revision).mkdir()
            data.update(
                state="rendering",
                message="Generating full-body motion with TMED…"
                if plan.motionfix
                else "Retiming motion and rendering a new comparison",
            )
            append(data, "assistant", "Rendering " + plan.describe() + ".")
            self.store.save(data)
            self.active.add(session)
            self.pool.submit(self.perform, session, revision, plan, undo_target)
            return self.public(data)
