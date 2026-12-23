"""Gait-conditioned sampling on the 22-joint ACCAD Quick Walk skeleton."""

import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

STATS = Path(__file__).with_name("gait_stats.json")
UP = np.array([0.0, 1.0, 0.0])
# Forward trunk pitch, additional neck pitch, swing gain, elbow flexion in degrees.
PROFILES = {
    "tired": (19, 16, 0.38, 19),
    "confident": (-8, -6, 0.88, 42),
    "energetic": (6, -2, 1.16, 79),
}


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def basis(poses):
    lateral = poses[:, 14] - poses[:, 18]
    forward = unit(np.cross(UP, lateral))
    side = np.cross(forward, UP)
    return forward, side


def gait(poses, forward, fps):
    """Condition both arms on thigh directions and their angular phase."""
    legs = unit(poses[:, [19, 15]] - poses[:, [18, 14]])
    strides = np.einsum("njk,nk->nj", legs, forward)
    velocity = np.gradient(strides, axis=0) * fps
    return np.column_stack((np.ones(len(poses)), strides, velocity))


def fit_statistics(poses, fps, training):
    """Fit a multivariate linear Gaussian model, including cross-arm covariance."""
    forward, _ = basis(poses)
    x = gait(poses, forward, fps)
    upper = unit(poses[:, [8, 12]] - poses[:, [7, 11]])
    lower = unit(poses[:, [9, 13]] - poses[:, [8, 12]])
    swing = np.arcsin(np.clip(np.einsum("njk,nk->nj", upper, forward), -1, 1))
    flexion = np.arccos(np.clip((upper * lower).sum(axis=2), -1, 1))
    y = np.column_stack((swing, flexion))
    x, y = x[training], y[training]
    # Mirror examples to balance the small number of observed strides.
    x = np.vstack([x, x[:, [0, 2, 1, 4, 3]]])
    y = np.vstack([y, y[:, [1, 0, 3, 2]]])
    weights = np.linalg.lstsq(x, y, rcond=None)[0]
    covariance = np.cov(y - x @ weights, rowvar=False)
    return {"weights": weights.tolist(), "covariance": covariance.tolist()}


def generate(poses, fps, style, intensity, seed):
    """Generate on the source clock. Preserve hips, legs, and every bone length."""
    if style not in PROFILES or not 0 <= intensity <= 1:
        raise ValueError("Invalid motion style or strength.")
    if intensity == 0:
        return poses.copy()
    stats = json.loads(STATS.read_text(encoding="utf-8"))
    forward, side = basis(poses)
    pitch, neck, gain, flex = PROFILES[style]
    count = len(poses)
    angles = gait(poses, forward, fps) @ np.asarray(stats["weights"])
    # Smooth correlated innovations in source time so a speed edit reuses the draw.
    noise = np.random.default_rng(seed).standard_normal((count, 4))
    noise = gaussian_filter1d(noise, fps * 0.12, axis=0)
    angles += noise @ np.linalg.cholesky(stats["covariance"]).T
    angles = gaussian_filter1d(angles, 1.3, axis=0)
    result = poses.copy()
    axis = -side
    lean = Rotation.from_rotvec(axis * np.deg2rad(pitch * intensity))
    for j in range(2, 14):
        result[:, j] = poses[:, 1] + lean.apply(poses[:, j] - poses[:, 1])
    nod = Rotation.from_rotvec(axis * np.deg2rad(neck * intensity))
    result[:, 5] = result[:, 4] + nod.apply(result[:, 5] - result[:, 4])
    for arm, shoulder in enumerate((7, 11)):
        swing = np.clip(angles[:, arm] * gain, -1.1, 0.85)
        bend = np.clip(
            np.deg2rad(flex) + 0.32 * (angles[:, arm + 2] - 1.25), 0.15, 1.85
        )
        outward = side * (1 if arm else -1)
        for link, angle in enumerate([swing, swing + bend]):
            parent = shoulder + link
            direction = forward * np.sin(angle[:, None]) - UP * np.cos(angle[:, None])
            direction = unit(direction + outward * (0.15 if not link else 0.025))
            bone = poses[:, parent + 1] - poses[:, parent]
            length = np.linalg.norm(bone, axis=1, keepdims=True)
            mixed = unit((1 - intensity) * unit(bone) + intensity * direction)
            result[:, parent + 1] = result[:, parent] + mixed * length
    return result
