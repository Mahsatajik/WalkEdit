"""Single-worker editing service with persistent undo history."""

from concurrent.futures import ThreadPoolExecutor
from threading import RLock
from uuid import uuid4

from .commands import parse_command
from .edits import CommandError, EditPlan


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

    def close(self):
        self.pool.shutdown(wait=True)

    def read(self, session):
        data = self.store.load(session)
        if data.get("source_key") != self.source_key:
            raise Conflict(
                "This session belongs to another motion or body model. Start a new session.",
            )
        if data["state"] == "rendering" and session not in self.active:
            data.update(
                state="failed",
                message="The server restarted during rendering. Send the command again.",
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
            "source": self.info,
        }

    def perform(self, session, revision, plan, undo_target):
        try:
            destination = self.store.session_path(session) / revision
            result = self.render(self.source, self.model, destination, plan.to_dict())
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

    def new_session(self):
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
            plan = EditPlan(**data["versions"][data["cursor"]]["plan"])
            append(data, "user", text)
            try:
                command = self.parser(text, plan, self.info["span"])
                if command.action != "undo":
                    if command.action != "edit" or not isinstance(
                        command.plan, EditPlan
                    ):
                        raise CommandError("Expected a timing edit or undo.")
                    command.plan.validate(self.info["span"])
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
