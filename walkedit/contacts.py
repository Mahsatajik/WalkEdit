"""Estimate toe contact and attenuate horizontal drift in Y-up skeletons."""

import numpy as np
from scipy.sparse import diags, eye
from scipy.sparse.linalg import spsolve

from .ik import correct_leg


def detect_contacts(toes, fps):
    """Estimate per-foot stance at the original capture speed."""
    if len(toes) < 3:
        return np.zeros(toes.shape[:2], dtype=bool)
    height = toes[:, :, 1]
    near_floor = height <= np.percentile(height, 5, axis=0) + 0.055
    speed = np.linalg.norm(np.gradient(toes, axis=0), axis=2) * fps
    contacts = near_floor & (speed <= 0.35)
    minimum = max(3, round(0.1 * fps))
    for foot in contacts.T:
        edges = np.flatnonzero(np.diff(np.r_[False, foot, False]))
        for start, stop in edges.reshape(-1, 2):
            if stop - start < minimum:
                foot[start:stop] = False
    return contacts


def stabilize(original, edited, fps, toe_ids, source_times, *, parents=None):
    """Solve for a smooth horizontal offset shared by every joint in each frame."""
    original, edited = np.asarray(original, float), np.asarray(edited, float)
    times = np.asarray(source_times, float)
    n = len(edited)
    if not n or not len(original) or not np.isfinite(fps) or fps <= 0:
        raise ValueError("Expected nonempty tracks and a positive frame rate.")
    if (
        times.shape != (n,)
        or not np.isfinite(times).all()
        or np.any(np.diff(times) < 0)
    ):
        raise ValueError("Supply one increasing source timestamp per edited frame.")
    stance = detect_contacts(original[:, list(toe_ids)], fps)
    indices = np.rint(times * fps).astype(int).clip(0, len(original) - 1)
    mask = stance[indices]
    # Do not bridge a swing skipped by a fast time map.
    gaps = (~stance).cumsum(axis=0)[indices]
    valid = mask[:-1] & mask[1:] & (np.diff(gaps, axis=0) == 0)
    toes = edited[:, list(toe_ids)][:, :, [0, 2]]

    def solve_offsets(points, active, penalty=0.012):
        if not active.any():
            return np.zeros((n, 2))
        diff = diags([-1.0, 1.0], [0, 1], shape=(n - 1, n), format="csr")
        curvature = diff[1:] - diff[:-1]
        weights = diags(active.sum(axis=1).astype(float))
        # Penalize residual slip, deviations from the input and acceleration.
        system = (
            diff.T @ weights @ diff + penalty * eye(n) + 0.8 * curvature.T @ curvature
        )
        drift = (np.diff(points, axis=0) * active[:, :, None]).sum(axis=1)
        offsets = spsolve(system.tocsc(), -diff.T @ drift)
        offsets /= np.maximum(1, np.linalg.norm(offsets, axis=1, keepdims=True) / 0.05)

        return offsets

    offsets = solve_offsets(toes, valid)

    def speed(track):
        distance = np.linalg.norm(np.diff(track, axis=0), axis=2)[valid]
        return round(float(distance.mean() * fps * 100), 2) if distance.size else None

    report = {
        "toes": list(toe_ids),
        "stance": mask.tolist(),
        "offsets": offsets.round(6).tolist(),
        "samples": int(valid.sum()),
        "before": speed(toes),
        "after": speed(toes + offsets[:, None, :]),
    }

    if parents is not None and valid.any():
        legs = []
        corrected = toes.copy()
        for i, toe in enumerate(toe_ids):
            shifts = solve_offsets(
                toes[:, i : i + 1], valid[:, i : i + 1], penalty=0.004
            )
            ids, positions = correct_leg(edited, parents, toe, shifts)
            positions = positions.round(6)
            legs.append({"ids": ids, "positions": positions.tolist()})
            corrected[:, i] = positions[:, 2, [0, 2]]
        report["ik"] = {"legs": legs, "after": speed(corrected)}
    return report
