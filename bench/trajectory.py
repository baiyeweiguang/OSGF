"""Evaluate camera centers only after both BA runs, with a proper rotation."""

import argparse
import csv
import json
import os
import zipfile
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np
from scipy.spatial.distance import pdist
from scipy.spatial.transform import Rotation


def align(x, y, similarity):
    xc = x - x.mean(0)
    yc = y - y.mean(0)
    u, d, vt = np.linalg.svd(xc.T @ yc)
    sign = np.array([1, 1, np.sign(np.linalg.det(u @ vt))])
    scale = (d @ sign) / np.square(xc).sum() if similarity else 1.0
    diff = scale * xc @ (u * sign) @ vt - yc
    return np.sqrt(np.square(diff).sum() / len(x)), scale


def reference(z, info):
    if info["kind"] == "bal":
        centers = []
        for img in info["files"]:
            file = img.replace("/images/", "/gt_dense_cameras/") + ".camera"
            centers.append(np.fromstring(z.read(file).splitlines()[7], sep=" "))
        y = np.stack(centers)
        if y.shape != (info["views"], 3):
            raise ValueError("bad reference poses")
        return slice(None), y, pdist(y).max(), "percent_diameter"
    with z.open(info["prefix"] + "mav0/state_groundtruth_estimate0/data.csv") as f:
        gt = np.loadtxt(f, delimiter=",", usecols=range(8))
    lever = np.array(info["T_BS"])[:3, 3]
    xyz = gt[:, 1:4] + Rotation.from_quat(gt[:, [5, 6, 7, 4]]).apply(lever)
    t = np.array(info["timestamps"])
    mask = (t >= gt[0, 0]) & (t <= gt[-1, 0])
    if mask.sum() < 3 or np.any(np.diff(gt[:, 0]) <= 0):
        raise ValueError("invalid time range")
    y = np.stack([np.interp(t[mask], gt[:, 0], a) for a in xyz.T], 1)
    return mask, y, 1.0, "m"


def evaluate(z, folder, run):
    info = json.loads((folder / "frontend.json").read_text())
    mask, y, diameter, unit = reference(z, info)
    sfm = info["kind"] == "bal"
    row = dict(
        graph=folder.name,
        total=info["total"],
        views=info["views"],
        matched=len(y),
        points=info["points"],
        alignment="Sim3" if sfm else "SE3",
        unit=unit,
        normalization=diameter if sfm else 1,
    )
    with np.load(run / folder.name / "centers.npz") as states:
        for k in ("initial", "osgf", "ceres"):
            xyz = states[k][mask]
            if xyz.shape != y.shape:
                raise ValueError("wrong trajectory size")
            err, s = align(xyz, y, sfm)
            row[k] = err * 100 / diameter if sfm else err
            row[k + "_scale"] = s
    return row


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("archive", "data", "run"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    with zipfile.ZipFile(a.archive) as z, (a.run / "summary.csv").open() as f:
        rows = [evaluate(z, a.data / r["graph"], a.run) for r in csv.DictReader(f)]
    with (a.run / "trajectory.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
