"""Sparse incremental SfM from a Strecha/openMVG archive. No reference extrinsics enter reconstruction."""

import argparse
import itertools
import json
import os
import time
import zipfile
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import cv2 as cv
import numpy as np
from scipy.spatial.transform import Rotation

cv.setNumThreads(2)
cv.ocl.setUseOpenCL(False)
SCENES = ("fountain-P11", "Herz-Jesus-P8", "entry-P10", "Herz-Jesus-P25", "castle-P19", "castle-P30")


def camera_path(name):
    return name.replace("/images/", "/gt_dense_cameras/") + ".camera"


def features(z, files):
    sift = cv.SIFT_create(nfeatures=4500)
    xy, descriptors = [], []
    for f in files:
        # The first three lines are K. Leave pose and evaluation to a separate program.
        with z.open(camera_path(f)) as c:
            K = np.loadtxt([c.readline() for _ in range(3)])
        im = cv.imdecode(np.frombuffer(z.read(f), np.uint8), cv.IMREAD_REDUCED_GRAYSCALE_2)
        if im is None:
            raise ValueError(f)
        kp, d = sift.detectAndCompute(im, None)
        uv = np.array([p.pt for p in kp], float)
        xy.append((2 * uv + 0.5 - K[:2, 2]) / np.diag(K)[:2])
        descriptors.append(np.sqrt(d / np.maximum(d.sum(axis=1, keepdims=True), 1e-12)))
    return xy, descriptors


def tracks(xy, desc, focal):
    # Match nearby images by filename. Verify each pair before merging, with
    # at most one feature per camera per connected component.
    links = []
    for i, D in enumerate(desc):
        index = cv.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=48))
        index.add([D])
        index.train()
        for j in range(i + 1, min(len(desc), i + 6)):
            pairs = [
                (a.trainIdx, a.queryIdx, a.distance / b.distance)
                for a, b in index.knnMatch(desc[j], k=2)
                if a.distance < 0.76 * b.distance
            ]
            if len(pairs) < 20:
                continue
            a, b, _ = map(np.array, zip(*pairs))
            _, mask = cv.findFundamentalMat(
                xy[i][a] * focal, xy[j][b] * focal, cv.USAC_MAGSAC, 1.6, 0.999, 3000
            )
            if mask is None or mask.sum() < 18:
                continue
            links.extend(
                (s, (i, k), (j, other)) for (k, other, s), keep in zip(pairs, mask.ravel()) if keep
            )
    root, members = {}, {}
    for _, a, b in sorted(links):
        for v in (a, b):
            if v not in root:
                root[v] = v
                members[v] = {v[0]: v[1]}
        x, y = root[a], root[b]
        if x == y or members[x].keys() & members[y].keys():
            continue
        if len(members[x]) < len(members[y]):
            x, y = y, x
        for i, k in members.pop(y).items():
            root[i, k] = x
            members[x][i] = k
    good = [t for t in members.values() if len(t) >= 2]
    if len(good) < 30:
        raise ValueError("insufficient consistent tracks")
    obs = np.full((len(xy), len(good), 2), np.nan)
    for h, t in enumerate(good):
        for i, k in t.items():
            obs[i, h] = xy[i][k]
    return obs


def seed(obs, f):
    candidates = []
    for i, j in itertools.combinations(range(len(obs)), 2):
        shared = np.flatnonzero(np.isfinite(obs[i, :, 0] + obs[j, :, 0]))
        if len(shared) >= 40:
            candidates.append((len(shared), i, j, shared))
    options = []
    for _, i, j, idx in sorted(candidates, reverse=True)[:16]:
        a, b = obs[i, idx], obs[j, idx]
        E, m = cv.findEssentialMat(a, b, np.eye(3), method=cv.RANSAC, prob=0.999, threshold=1.2 / f)
        if E is None or E.shape != (3, 3):
            continue
        n, R, t, m = cv.recoverPose(E, a, b, np.eye(3), mask=m)
        if n < 30:
            continue
        rays = np.c_[a, np.ones(len(a))] @ R.T
        angle = np.linalg.norm(rays[:, :2] / rays[:, 2:] - b, axis=1)
        score = n * min(0.12, np.median(angle[m.ravel() > 0]))
        options.append((score, i, j, R, t.ravel()))
    if not options:
        raise ValueError("no valid two-view seed")
    _, i, j, R, t = max(options, key=lambda x: x[0])
    return {i: np.c_[np.eye(3), np.zeros(3)], j: np.c_[R, t]}


def triangulate(obs, poses, X, score, j, f):
    for i in poses:
        if i == j:
            continue
        ids = np.flatnonzero(np.isfinite(obs[i, :, 0] + obs[j, :, 0]))
        if not len(ids):
            continue
        a, b = obs[i, ids], obs[j, ids]
        A, B = poses[i], poses[j]
        h = cv.triangulatePoints(A, B, a.T, b.T).T
        with np.errstate(divide="ignore", invalid="ignore"):
            p = h[:, :3] / h[:, 3:]
            u, v = p @ A[:, :3].T + A[:, 3], p @ B[:, :3].T + B[:, 3]
            e = f * np.maximum(
                np.linalg.norm(u[:, :2] / u[:, 2:] - a, axis=1),
                np.linalg.norm(v[:, :2] / v[:, 2:] - b, axis=1),
            )
            ray = np.c_[a, np.ones(len(a))] @ A[:, :3] @ B[:, :3].T
            sine = np.linalg.norm(ray[:, :2] / ray[:, 2:] - b, axis=1)
            quality = sine / (1 + e)
        good = (u[:, 2] > 0) & (v[:, 2] > 0) & (e < 2.5) & (sine > 0.008) & (quality > score[ids])
        X[ids[good]] = p[good]
        score[ids[good]] = quality[good]


def reconstruct(obs, f):
    poses = seed(obs, f)
    X = np.zeros((obs.shape[1], 3))
    score = np.zeros(len(X))
    triangulate(obs, poses, X, score, list(poses)[-1], f)
    while len(poses) < len(obs):
        candidates = []
        for i in sorted(set(range(len(obs))) - poses.keys()):
            ids = np.flatnonzero((score > 0) & np.isfinite(obs[i, :, 0]))
            candidates.append((len(ids), i, ids))
        for n, i, ids in sorted(candidates, reverse=True):
            if n < 12:
                break
            ok, r, t, mask = cv.solvePnPRansac(
                X[ids],
                obs[i, ids],
                np.eye(3),
                None,
                iterationsCount=1200,
                reprojectionError=4 / f,
                confidence=0.999,
                flags=cv.SOLVEPNP_EPNP,
            )
            if not ok or len(mask) < 12:
                continue
            ids = ids[mask.ravel()]
            r, t = cv.solvePnPRefineLM(X[ids], obs[i, ids], np.eye(3), None, r, t)
            poses[i] = np.c_[cv.Rodrigues(r)[0], t]
            triangulate(obs, poses, X, score, i, f)
            break
        else:
            break
    frame_ids = sorted(poses)
    P = np.stack([poses[i] for i in frame_ids])
    obs = obs[frame_ids]
    ij = []
    for i, T in enumerate(P):
        q = X @ T[:, :3].T + T[:, 3]
        err = np.linalg.norm(q[:, :2] / np.maximum(q[:, 2:], 1e-12) - obs[i], axis=1) * f
        idx = np.flatnonzero((err < 5.0) & (q[:, 2] > 0) & (score > 0))
        ij.append(np.c_[np.full(len(idx), i), idx])
    i, j = np.concatenate(ij).T
    active = np.bincount(j, minlength=len(X)) >= 2
    i, j = i[active[j]], j[active[j]]
    if np.min(np.bincount(i, minlength=len(P))) < 6:
        raise ValueError("poor camera support")
    # Convert CV (+z forward, +y down) to BAL (-z forward, +y up).
    P[:, 1:, :] *= -1
    cameras = np.c_[
        Rotation.from_matrix(P[:, :, :3]).as_rotvec(),
        P[:, :, 3],
        np.full(len(P), f),
        np.zeros((len(P), 2)),
    ]
    rows = np.c_[i, active.cumsum()[j] - 1, obs[i, j] * [f, -f]]
    return frame_ids, cameras, X[active], rows


def run(z, scene, folder):
    cv.setRNGSeed(27)
    start = time.perf_counter()
    files = sorted(n for n in z.namelist() if "/" + scene + "/images/" in n and n.endswith(".jpg"))
    if not files:
        raise ValueError("missing " + scene)
    xy, desc = features(z, files)
    f = 1380.0
    obs = tracks(xy, desc, f)
    ids, c, X, y = reconstruct(obs, f)
    seconds = time.perf_counter() - start
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "graph.txt").open("x") as out:
        print(len(c), len(X), len(y), file=out)
        np.savetxt(out, y, fmt=["%d", "%d", "%.17g", "%.17g"])
        np.savetxt(out, c.ravel(), fmt="%.17g")
        np.savetxt(out, X.ravel(), fmt="%.17g")
    info = dict(
        name=scene,
        kind="bal",
        total=len(files),
        views=len(ids),
        points=len(X),
        obs=len(y),
        files=[files[i] for i in ids],
        frontend_s=seconds,
        virtual_focal=f,
    )
    (folder / "frontend.json").write_text(json.dumps(info, indent=2) + "\n")
    print(scene, len(ids), "/", len(files), len(X), len(y), round(seconds, 2), "s", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--scenes", nargs="+", default=SCENES)
    a = p.parse_args()
    with zipfile.ZipFile(a.archive) as z:
        for scene in a.scenes:
            if scene not in SCENES:
                raise ValueError(scene)
            run(z, scene, a.out / scene)
