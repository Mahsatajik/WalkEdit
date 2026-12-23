"""Trusted world-space motion file adapter."""

from pathlib import Path

import numpy as np

from .timing import interpolate, resample_rotations, source_times


def motion_info(path):
    import torch

    saved = torch.load(path, map_location="cpu", weights_only=True)
    frames = len(saved["smpl_params_global"]["transl"])
    fps = float(saved.get("fps", 30))
    if not np.isfinite(fps) or not 1 <= fps <= 240 or frames < 2 or frames / fps > 30:
        raise ValueError(
            "Use a motion with at least two frames, 1-240 FPS, and at most 30 seconds."
        )
    return {
        "frames": frames,
        "fps": fps,
        "seconds": frames / fps,
        "span": (frames - 1) / fps,
    }


def edit_motion(source, output, speed, start, end, transition=0):
    import torch

    if Path(source).resolve() == Path(output).resolve():
        raise ValueError("Use a different path for the edited motion.")
    saved = torch.load(source, map_location="cpu", weights_only=True)
    world = saved["smpl_params_global"]
    translation = world["transl"].numpy()
    source_fps = float(saved.get("fps", 30))
    output_fps = 30
    times = source_times(
        len(translation), source_fps, output_fps, speed, start, end, transition
    )
    clock = np.arange(len(translation)) / source_fps
    edited = {
        "transl": torch.as_tensor(
            interpolate(translation, clock, times), dtype=world["transl"].dtype
        )
    }

    for key in ("global_orient", "body_pose"):
        tensor = world[key]
        values = resample_rotations(tensor.numpy(), clock, times)
        edited[key] = torch.as_tensor(values, dtype=tensor.dtype)

    betas = world["betas"]
    if betas.ndim == 1:
        betas = betas.unsqueeze(0)
    if len(betas) == 1:
        edited["betas"] = betas.expand(len(times), -1).clone()
    elif len(betas) == len(clock):
        edited["betas"] = torch.as_tensor(
            interpolate(betas.numpy(), clock, times), dtype=betas.dtype
        )
    else:
        raise ValueError("Expected one shape vector or one per input frame.")

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"smpl_params_global": edited, "fps": output_fps}, output)
    return {
        "source_frames": len(clock),
        "source_fps": source_fps,
        "source_times": times.tolist(),
        "output_fps": output_fps,
    }


def retime_gvhmr(source, output, speed, start, end, transition=0):
    metadata = edit_motion(source, output, speed, start, end, transition)
    print(
        f"{metadata['source_frames']} input frames -> {len(metadata['source_times'])} output frames at {metadata['output_fps']} fps"
    )
