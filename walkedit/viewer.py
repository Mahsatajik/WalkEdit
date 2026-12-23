"""Portable world-space joint tracks for the browser. No model weights or meshes."""

import json

import numpy as np

from .contacts import stabilize


def write_tracks(
    path,
    original,
    edited,
    parents,
    fps,
    *,
    head,
    toes=None,
    source_times=None,
    before_keys=None,
):
    parents = [int(p) for p in parents]
    if (
        not parents
        or parents[0] != -1
        or any(not 0 <= parent < i for i, parent in enumerate(parents[1:], 1))
    ):
        raise ValueError("Expected one root and parent-first joint order.")
    if not 0 <= head < len(parents):
        raise ValueError("Invalid head joint.")
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("Invalid frame rate.")

    def encode(frames):
        frames = np.asarray(frames, dtype=float)
        if frames.shape[1:] != (len(parents), 3) or not len(frames):
            raise ValueError("Expected non-empty frames of XYZ joint positions.")
        if not np.isfinite(frames).all():
            raise ValueError("Joint positions must be finite.")
        return frames.round(4).tolist()

    tracks = {
        "fps": float(fps),
        "head": head,
        "parents": parents,
        "original": encode(original),
        "edited": encode(edited),
    }
    if before_keys is not None:
        tracks["before_keys"] = encode(before_keys)
    if toes is not None:
        tracks["contact"] = stabilize(
            tracks["original"],
            tracks["edited"],
            fps,
            toes,
            source_times,
            parents=parents,
        )
    path.write_text(json.dumps(tracks, separators=(",", ":")), encoding="utf-8")
