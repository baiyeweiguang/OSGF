"""Generated continuous stereo graph. No source photographs or KITTI points."""

import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

rng = np.random.default_rng(20261226)
n, span, births = 10000, 6, 110
m = (n - span + 1) * births
base = 0.54
i = np.arange(n)
center = np.c_[0.08 * i, 1.5 * np.sin(i / 120), 2 * np.sin(i / 150)]
rot = Rotation.from_rotvec(
    np.c_[0.02 * np.sin(i / 150), 0.1 * np.sin(i / 300), 0.03 * np.sin(i / 200)]
).as_matrix()
initial = Rotation.from_rotvec(rng.normal(0, 0.0007, (n, 3))).as_matrix() @ rot
initial[0] = rot[0]
cam = center + rng.normal(0, 0.004, (n, 3))
cam[0] = center[0]
start = np.repeat(np.arange(n - span + 1), births)
depth = rng.uniform(5, 35, m)
ray = np.c_[rng.uniform(-0.55, 0.55, m), rng.uniform(-0.25, 0.25, m), np.ones(m)]
points = center[start] + np.einsum("nji,nj->ni", rot[start], ray * depth[:, None])
with Path(sys.argv[1]).open("xb") as f:
    np.array([n, m, m * span], "<i4").tofile(f)
    np.array([base], "<f8").tofile(f)
    np.c_[initial.reshape(-1, 9), cam].astype("<f8").tofile(f)
    np.c_[start, np.full(m, span)].astype("<i4").tofile(f)
    (points + rng.normal(0, 0.015, points.shape)).astype("<f8").tofile(f)
    for a in range(0, m, 20000):
        s = slice(a, a + 20000)
        ids = start[s, None] + np.arange(span)
        q = np.einsum("...ij,...j->...i", rot[ids], points[s, None] - center[ids])
        assert q[..., 2].min() > 0
        y = q[..., [0, 1, 0]].copy()
        y[..., 2] -= base
        y /= q[..., 2:]
        y += rng.normal(0, 0.4 / 700, y.shape)
        y.astype("<f8").tofile(f)
print(n, m, m * span)
