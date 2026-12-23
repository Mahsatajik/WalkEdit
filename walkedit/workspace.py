"""Single-worker editing service with persistent undo history."""

from concurrent.futures import ThreadPoolExecutor
from threading import RLock
from uuid import uuid4

from .commands import parse_command
from .edits import CommandError, EditPlan
from .reconstruction import fingerprint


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
            source = (
                destination.parent / "original.pt"
                if self.store.load(session).get("uploaded")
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
        return self.public(data)

    def artifact(self, session, revision, filename):
        with self.lock:
            self.read(session)
            return self.store.artifact(session, revision, filename)

    def status(self, session):
        with self.lock:
            return self.public(self.read(session))

    def message(self, session, text):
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
            append(data, "user", text)
            try:
                command = self.parser(text, plan, info["span"])
                if command.action != "undo":
                    if command.action != "edit" or not isinstance(
                        command.plan, EditPlan
                    ):
                        raise CommandError("Expected a timing edit or undo.")
                    command.plan.validate(info["span"])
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
                message="Retiming SMPL-X and rendering a new comparison",
            )
            append(data, "assistant", "Rendering " + plan.describe() + ".")
            self.store.save(data)
            self.active.add(session)
            self.pool.submit(self.perform, session, revision, plan, undo_target)
            return self.public(data)
