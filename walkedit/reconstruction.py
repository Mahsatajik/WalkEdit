"""Bounded local MP4 decoding and isolated SMPL-X reconstruction."""

import hashlib
import subprocess
import sys
from pathlib import Path

from .motion import motion_info

ROOT = Path(__file__).resolve().parents[1]
MAX_BYTES = 50 * 1024 * 1024


def fingerprint(*assets):
    digest = hashlib.sha256()
    for asset in assets:
        with asset.open("rb") as stream:
            while block := stream.read(1024 * 1024):
                digest.update(block)
    return digest.hexdigest()


def normalize(video, clip, log):
    import imageio_ffmpeg

    # Limit decoded frames even if the container reports a false duration.
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-nostdin",
        "-v",
        "error",
        "-xerror",
        "-protocol_whitelist",
        "file",
        "-f",
        "mov",
        "-enable_drefs",
        "0",
        "-max_pixels",
        "8294400",
        "-i",
        str(video),
        "-map",
        "0:v:0",
        "-an",
        "-vf",
        "fps=30,scale=w='min(960,iw)':h='min(960,ih)':force_original_aspect_ratio=decrease:force_divisible_by=2,setsar=1",
        "-frames:v",
        "301",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-progress",
        "pipe:1",
        str(clip),
    ]
    completed = subprocess.run(
        command, stdout=subprocess.PIPE, stderr=log, timeout=90, check=False, text=True
    )
    counts = [
        int(line[6:])
        for line in completed.stdout.splitlines()
        if line.startswith("frame=")
    ]
    if completed.returncode or not counts or counts[-1] < 6:
        raise ValueError("Use a readable MP4 with at least 0.2 seconds of video.")
    if counts[-1] > 300:
        raise ValueError("Trim the clip to 10 seconds or less.")


def reconstruct(video, detector, model, output, progress):
    clip = output.with_name("normalized.mp4")
    try:
        with output.with_name("fit.log").open("w") as log:
            normalize(video, clip, log)
            progress("Detecting body landmarks and fitting the 3D body…")
            job = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "fit_smplx.py"),
                    str(clip),
                    str(detector),
                    str(model),
                    str(output),
                ],
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=900,
                check=False,
            )
            if job.returncode:
                raise ValueError(
                    "Fitting failed. Keep one person fully visible and check fit.log and the model files."
                )
        return motion_info(output)
    except subprocess.TimeoutExpired as exc:
        raise ValueError("Reconstruction timed out. Try a shorter clip.") from exc
    finally:
        clip.unlink(missing_ok=True)
