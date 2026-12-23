"""Approximate TMED features from the bundled Y-up ACCAD joint track."""

import numpy as np
from scipy.spatial.transform import Rotation

from .generation import UP, basis, unit

# TMED pelvis, hips, spine, legs, neck, collars, head, arms. ACCAD lacks
# distinct collar and spine landmarks, so interpolate these below.
SOURCE = [0, 18, 14, 2, 19, 15, 3, 20, 16, 3, 21, 17, 4, 6, 10, 5, 7, 11, 8, 12, 9, 13]
TARGET = [0, 0, 3, 6, 12, 15, 6, 16, 18, 20, 6, 17, 19, 21, 2, 5, 8, 11, 1, 4, 7, 10]
PARENTS = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19]
# Outgoing bone and approximate bind direction in the parent's frame.
BONES = {
    1: (4, [0, -1, 0]),
    2: (5, [0, -1, 0]),
    3: (6, [0, 1, 0]),
    4: (7, [0, -1, 0]),
    5: (8, [0, -1, 0]),
    6: (9, [0, 1, 0]),
    7: (10, [0, -0.4, 1]),
    8: (11, [0, -0.4, 1]),
    9: (12, [0, 1, 0]),
    12: (15, [0, 1, 0]),
    16: (18, [1, 0, 0]),
    17: (19, [-1, 0, 0]),
    18: (20, [1, 0, 0]),
    19: (21, [-1, 0, 0]),
}


def heading(poses):
    forward, right = basis(poses)
    return np.stack([-right, -forward, np.broadcast_to(UP, right.shape)], axis=-1)


def encode(poses):
    frames = len(poses)
    joints = poses[:, SOURCE].copy()
    joints[:, 9] = (joints[:, 6] + joints[:, 12]) / 2
    joints[:, 13:15] = (joints[:, 12:13] + joints[:, 16:18]) / 2
    axes = heading(poses)
    root = axes[:, :, [0, 2, 1]].copy()
    root[:, :, 2] *= -1
    prev = np.maximum(np.arange(frames) - 1, 0)
    velocity = np.einsum("nji,nj->ni", root[prev], poses[:, 0] - poses[prev, 0])
    yaw = axes[prev].transpose(0, 2, 1) @ axes
    local = (joints - joints[:, :1]) @ axes

    # Shortest swing per bone. Twist about an observed bone is ambiguous.
    rotations = [root]
    relative = []
    for i, parent in enumerate(PARENTS[1:], 1):
        parent_rot = rotations[parent]
        delta = np.broadcast_to(np.eye(3), parent_rot.shape)
        if i in BONES:
            child, bind = BONES[i]
            target = unit(
                np.einsum("nji,nj->ni", parent_rot, joints[:, child] - joints[:, i])
            )
            axis = np.cross(bind, target)
            angle = np.arctan2(np.linalg.norm(axis, axis=1), target @ bind)
            delta = Rotation.from_rotvec(unit(axis) * angle[:, None]).as_matrix()
        rotations.append(parent_rot @ delta)
        relative.append(delta)
    matrices = [axes.transpose(0, 2, 1) @ root, yaw, *relative]
    return np.column_stack(
        [
            velocity,
            *(r[:, :2].reshape(frames, 6) for r in matrices),
            local.reshape(frames, 66),
        ]
    )


def decode(features, poses, parents):
    if features.shape != (len(poses), 207) or not np.isfinite(features).all():
        raise ValueError("Invalid TMED prediction.")
    # Integrate heading and pelvis velocity, starting in the source frame.
    steps = np.arctan2(features[:, 12], features[:, 9])
    steps[0] = 0
    axes = (
        heading(poses)[0]
        @ Rotation.from_euler("z", steps.cumsum()[:, None]).as_matrix()
    )
    x = unit(features[:, 3:6])
    z = unit(np.cross(x, features[:, 6:9]))
    orientation = axes @ np.stack([x, np.cross(z, x), z], axis=1)
    velocity = np.einsum("nij,nj->ni", orientation[:-1], features[1:, :3])
    output = np.empty_like(poses)
    output[0, 0] = poses[0, 0]
    output[1:, 0] = output[0, 0] + velocity.cumsum(axis=0)
    # Use the joint head directly instead of evaluating a parametric body.
    joints = features[:, 141:].reshape(-1, 22, 3) @ axes.transpose(0, 2, 1)
    for i, parent in enumerate(parents[1:], 1):
        length = np.linalg.norm(poses[:, i] - poses[:, parent], axis=1, keepdims=True)
        bone = joints[:, TARGET[i]] - joints[:, TARGET[parent]]
        output[:, i] = output[:, parent] + unit(bone) * length
    return output
