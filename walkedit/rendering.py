"""Trusted rendering worker. Chat text is never executed as code or a shell command."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

from .storage import write_json

ROOT = Path(__file__).resolve().parents[1]


def render_edit(source, body_model, destination, plan):
    import smplx
    import torch

    from render_smplx import load_geometry, render_comparison

    from .edits import EditPlan
    from .motion import edit_motion
    from .viewer import write_tracks

    torch.set_num_threads(4)
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    plan = EditPlan(**plan)
    metadata = edit_motion(
        Path(source),
        destination / "edited.pt",
        plan.speed,
        plan.start,
        plan.end,
        plan.transition,
    )
    model = smplx.SMPLX(str(body_model), num_betas=10, use_pca=False)
    original, fps, original_joints = load_geometry(Path(source), model)
    edited, edited_fps, edited_joints = load_geometry(destination / "edited.pt", model)
    if fps != edited_fps:
        # The renderer compares at one output clock, so resample the reference too.
        edit_motion(Path(source), destination / "reference.pt", 1, None, None)
        original, fps, original_joints = load_geometry(
            destination / "reference.pt", model
        )
    write_tracks(
        destination / "joints.json",
        original_joints,
        edited_joints,
        model.parents[:22].tolist(),
        fps,
        head=15,
        toes=[10, 11],
        source_times=metadata["source_times"],
    )
    label = f"Retimed / {plan.speed:g}x" + (
        " / interval" if plan.start is not None else ""
    )
    render_comparison(
        original,
        edited,
        fps,
        model.faces,
        destination / "comparison.mp4",
        plan.speed,
        edited_label=label,
    )
    frames = metadata["source_frames"]
    source_fps = metadata["source_fps"]
    result = {
        "plan": plan.to_dict(),
        "viewer": True,
        "source_sha256": hashlib.sha256(Path(source).read_bytes()).hexdigest(),
        "source_frames": frames,
        "source_fps": source_fps,
        "source_seconds": frames / source_fps,
        "source_span": (frames - 1) / source_fps,
        "edited_frames": len(edited),
        "edited_seconds": len(edited) / fps,
        "output_fps": fps,
        "source_times": metadata["source_times"],
        "note": "The shorter motion holds its final pose while the longer motion finishes. Comparison includes a 0.4-second end hold.",
    }
    (destination / "edit.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    return result


def subprocess_render(source, body_model, destination, plan):
    write_json(destination / "request.json", plan)
    with (destination / "render.log").open("w", encoding="utf-8") as log:
        completed = subprocess.run(
            [
                sys.executable,
                str(ROOT / "chat_render.py"),
                str(source),
                str(body_model),
                str(destination),
            ],
            check=False,
            cwd=ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=900,
        )
    if completed.returncode:
        raise RuntimeError(
            "Rendering failed. Check the local render.log and OpenGL / body model setup. Your previous edit is unchanged."
        )
    return json.loads((destination / "edit.json").read_text(encoding="utf-8"))
