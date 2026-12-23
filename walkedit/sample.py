"""Editable ACCAD sample for testing command interpretation without body models."""

import json
from pathlib import Path

import numpy as np

from . import tmed
from .generation import generate, unit
from .storage import write_json
from .timing import interpolate, source_times
from .viewer import write_tracks

SAMPLE = Path(__file__).resolve().parents[1] / "web/walk-demo.json"


def sample_info():
    data = json.loads(SAMPLE.read_text(encoding="utf-8"))
    frames, fps = len(data["original"]), data["fps"]
    return {
        "frames": frames,
        "fps": fps,
        "seconds": frames / fps,
        "span": (frames - 1) / fps,
        "sample": True,
    }


def render_sample(destination, plan):
    data = json.loads(SAMPLE.read_text(encoding="utf-8"))
    original = np.asarray(data["original"])
    fps = data["fps"]
    timing = {k: plan[k] for k in ("speed", "start", "end", "transition")}
    times = source_times(len(original), fps, fps, **timing)
    clock = np.arange(len(original)) / fps
    edited = interpolate(original, clock, times)
    if plan.get("motionfix"):
        prediction = tmed.edit(
            original, data["parents"], plan["motionfix"], plan["seed"]
        )
        edited = interpolate(prediction, clock, times)
    elif plan.get("style"):
        draw = generate(
            original, fps, plan["style"], plan["strength"] / 100, plan["seed"]
        )
        styled = interpolate(draw, clock, times)
        # Match the timing-only skeleton even between source samples.
        baseline = edited.copy()
        for joint in range(2, 14):
            parent = data["parents"][joint]
            bone = baseline[:, joint] - baseline[:, parent]
            direction = unit(styled[:, joint] - styled[:, parent])
            edited[:, joint] = edited[:, parent] + direction * np.linalg.norm(
                bone, axis=1, keepdims=True
            )
    write_tracks(
        destination / "joints.json",
        original,
        edited,
        data["parents"],
        fps,
        head=data["head"],
        toes=None if plan.get("motionfix") else data["contact"]["toes"],
        source_times=times,
    )
    result = {
        "plan": plan,
        "viewer": True,
        "sample": True,
        "edited_frames": len(times),
        "edited_seconds": len(times) / fps,
        "output_fps": fps,
        "source_times": times.tolist(),
    }
    write_json(destination / "edit.json", result)
    return result
