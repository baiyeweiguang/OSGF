"""Regression for geometric alignment and a complete stereo graph/BA round trip."""

import csv
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

repo = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(repo / "bench"), str(repo / "frontend")]
from stereo_graph import pack
from trajectory import align

rng = np.random.default_rng(24)
points = rng.standard_normal((80, 3))
target = 2.5 * Rotation.from_rotvec([0.3, -0.7, 0.2]).apply(points) + [4, 5, 6]
error, scale = align(points, target, True)
np.testing.assert_allclose([error, scale], [0, 2.5], atol=1e-12)
if align(points, target, False)[0] < 0.1 or align(points, target * [1, 1, -1], True)[0] < 0.1:
    raise AssertionError("rigid fit changed scale or similarity fit admitted a reflection")

n, f, baseline = 12, 500.0, 0.15
centers = np.zeros((n, 3))
centers[:, 0] = np.arange(n) * 0.04
rotations = np.tile(np.eye(3), (n, 1, 1))
points[:, 2] += 7.0
measurements = []
for c in centers:
    x = points - c
    obs = f * (x[:, [0, 1, 0]] - [0.0, 0.0, baseline]) / x[:, 2:]
    measurements.append(obs + rng.normal(0, 0.1, obs.shape))
centers[1:] += rng.normal(0, 0.001, (n - 1, 3))
with tempfile.TemporaryDirectory(dir=os.environ.get("OSGF_BUILD_DIR", repo / "build")) as temp:
    data = Path(temp) / "fixture"
    data.mkdir()
    pack(
        data,
        "fixture",
        rotations,
        centers,
        measurements,
        [np.arange(len(points))] * n,
        f,
        np.zeros(2),
        baseline,
    )
    out = Path(temp) / "results"
    subprocess.run([sys.executable, repo / "bench" / "run.py", out, data], check=True)
    with (out / "summary.csv").open() as file:
        row = next(csv.DictReader(file))
    if max(float(row[k + "_sse"]) for k in ("osgf", "ceres")) >= float(row["initial_sse"]):
        raise AssertionError("stereo cost did not decrease")
