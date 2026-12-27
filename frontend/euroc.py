"""Rectified stereo VO from a EuRoC MAV zip. Optional gyro initialization of temporal LK."""

import argparse
import json
import os
import time
import zipfile
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import cv2 as cv
import numpy as np
import yaml
from scipy.spatial.transform import Rotation
from stereo_graph import pack

cv.setNumThreads(2)
cv.ocl.setUseOpenCL(False)


def calibration(z, root):
    K = []
    D = []
    T = []
    for i in range(2):
        c = yaml.safe_load(z.read(root + f"cam{i}/sensor.yaml"))
        fx, fy, x, y = c["intrinsics"]
        K.append(np.array([[fx, 0, x], [0, fy, y], [0, 0, 1.0]]))
        if c["distortion_model"] != "radial-tangential":
            raise ValueError("expected radtan camera")
        D.append(np.array(c["distortion_coefficients"]))
        T.append(np.array(c["T_BS"]["data"]).reshape(4, 4))
        size = tuple(c["resolution"])
    rel = np.linalg.inv(T[1]) @ T[0]
    R0, R1, P, Q, *_ = cv.stereoRectify(
        K[0],
        D[0],
        K[1],
        D[1],
        size,
        rel[:3, :3].copy(),
        rel[:3, 3:].copy(),
        flags=cv.CALIB_ZERO_DISPARITY,
        alpha=0,
    )
    maps = [
        cv.initUndistortRectifyMap(k, d, r, p, size, cv.CV_16SC2)
        for k, d, r, p in zip(K, D, [R0, R1], [P, Q])
    ]
    return P[:, :3].copy(), -Q[0, 3] / P[0, 0], maps, T[0], R0 @ T[0][:3, :3].T


def rotation_prior(z, root, axis):
    with z.open(root + "imu0/data.csv") as file:
        data = np.loadtxt(file, delimiter=",", usecols=range(4))
    # Map the IMU angular rate to the rectified left camera.
    sensor = yaml.safe_load(z.read(root + "imu0/sensor.yaml"))
    imu = np.array(sensor["T_BS"]["data"]).reshape(4, 4)
    omega = data[:, 1:] @ (axis @ imu[:3, :3]).T
    t = data[:, 0]

    def relative(a, b):
        if a < t[0] or b > t[-1]:
            return np.eye(3)
        idx = np.searchsorted(t, [a, b])
        bounds = np.r_[a, t[idx[0] : idx[1]], b]
        mid = 0.5 * (bounds[1:] + bounds[:-1])
        rates = np.stack([np.interp(mid, t, d) for d in omega.T], 1)
        rotations = Rotation.from_rotvec(-rates * np.diff(bounds)[:, None] * 1e-9).as_matrix()
        result = np.eye(3)
        for r in rotations:
            result = r @ result
        return result

    return relative


def flow(left, right, p, guess):
    p = np.ascontiguousarray(p, np.float32)
    q, valid, err = cv.calcOpticalFlowPyrLK(
        left,
        right,
        p,
        np.array(guess, dtype=np.float32, order="C"),
        winSize=(21, 21),
        maxLevel=3,
        flags=cv.OPTFLOW_USE_INITIAL_FLOW,
    )
    reverse, ok, _ = cv.calcOpticalFlowPyrLK(
        right, left, q, p.copy(), winSize=(21, 21), maxLevel=1, flags=cv.OPTFLOW_USE_INITIAL_FLOW
    )
    good = (
        (valid.ravel() != 0)
        & (ok.ravel() != 0)
        & (err.ravel() < 25)
        & (np.linalg.norm(reverse - p, axis=1) < 0.8)
    )
    good &= ((q > 8) & (q < np.array(right.shape[::-1]) - 9)).all(axis=1)
    return q, good


def detect(left, right, xy, disparity):
    mask = np.full(left.shape, 255, np.uint8)
    mask[:10] = mask[-10:] = 0
    mask[:, :24] = mask[:, -10:] = 0
    for u in np.rint(xy).astype(int):
        cv.circle(mask, tuple(u), 10, 0, -1)
    if len(xy) < 650:
        extras = cv.goodFeaturesToTrack(left, 650 - len(xy), 0.012, 10, mask=mask, blockSize=5)
        if extras is not None:
            xy = np.vstack([xy, extras.reshape(-1, 2)])
    guess = xy.copy()
    guess[:, 0] -= 16.0
    guess[: len(disparity), 0] = xy[: len(disparity), 0] - disparity
    q, good = flow(left, right, xy, guess)
    disp = xy[:, 0] - q[:, 0]
    good &= (np.abs(xy[:, 1] - q[:, 1]) < 1.0) & (disp > 3) & (disp < 105)
    return np.c_[xy, q[:, 0]][good], good[: len(disparity)]


def estimate(a, b, K, B):
    if len(a) < 12:
        raise ValueError("insufficient temporal matches")
    f = K[0, 0]
    center = K[:2, 2]
    Z = f * B / (a[:, 0] - a[:, 2])
    points = np.c_[(a[:, :2] - center) / f, np.ones(len(a))] * Z[:, None]
    image = np.ascontiguousarray(b[:, :2], float)
    ok, r, t, inliers = cv.solvePnPRansac(
        points,
        image,
        K,
        None,
        iterationsCount=200,
        reprojectionError=2.5,
        confidence=0.999,
        flags=cv.SOLVEPNP_EPNP,
    )
    if not ok or len(inliers) < 12:
        raise ValueError("motion estimation failed")
    i = inliers.ravel()
    r, t = cv.solvePnPRefineLM(points[i], image[i], K, None, r, t)
    R = cv.Rodrigues(r)[0]
    v = points @ R.T + t.ravel()
    pred = (v[:, [0, 1, 0]] - [0, 0, B]) * f / v[:, 2:] + center[[0, 1, 0]]
    keep = (np.max(abs(pred - b), axis=1) < 3.0) & (v[:, 2] > 0)
    return R, t.ravel(), keep


def run(z, prefix, folder, gyro, stride):
    cv.setRNGSeed(27)
    tic = time.perf_counter()
    root = prefix + "mav0/"
    K, B, maps, T, axis = calibration(z, root)
    prior = rotation_prior(z, root, axis) if gyro else None
    stamps = sorted(
        int(Path(n).stem)
        for n in z.namelist()
        if n.startswith(root + "cam0/data/") and n.endswith(".png")
    )
    times = stamps[::stride]
    if len(times) < 2:
        raise ValueError("no sequence")
    R = np.empty((len(times), 3, 3))
    R[0] = np.eye(3)
    C = np.zeros((len(times), 3))
    ids = []
    stack = []
    count = 0
    last = None
    for i, stamp in enumerate(times):

        def image(h, stamp=stamp):
            buf = z.read(root + f"cam{h}/data/{stamp}.png")
            return cv.remap(
                cv.imdecode(np.frombuffer(buf, np.uint8), cv.IMREAD_GRAYSCALE),
                *maps[h],
                cv.INTER_LINEAR,
            )

        # Independent exposure control can cause large inter-camera brightness jumps.
        left, right = cv.equalizeHist(image(0)), cv.equalizeHist(image(1))
        if i == 0:
            y, _ = detect(left, right, np.empty((0, 2), np.float32), [])
            active = np.arange(len(y))
            age = np.ones(len(y), int)
        else:
            a = stack[-1]
            guess = a[:, :2]
            if gyro:
                H = K @ prior(times[i - 1], stamp) @ np.linalg.inv(K)
                h = np.c_[guess, np.ones(len(a))] @ H.T
                guess = h[:, :2] / h[:, 2:]
            xy, mask = flow(last, left, a[:, :2], guess)
            y, stereo = detect(left, right, xy[mask], a[mask, 0] - a[mask, 2])
            ix = np.flatnonzero(mask)[stereo]
            try:
                dR, t, ok = estimate(a[ix], y[: len(ix)], K, B)
            except ValueError as exc:
                raise ValueError(f"frame {i}, {len(ix)} temporal matches") from exc
            R[i] = dR @ R[i - 1]
            C[i] = C[i - 1] - R[i].T @ t
            # Limit the length of individual contiguous tracks, keeping overlaps.
            keep = ok & (age[ix] < 12 + ids[-1][ix] % 7)
            j = np.flatnonzero(keep)
            active = count + np.arange(len(y))
            active[j] = ids[-1][ix[j]]
            new_age = np.ones(len(y), int)
            new_age[j] = age[ix[j]] + 1
            age = new_age
        stack.append(y)
        ids.append(active)
        count += len(y)
        last = left
        if i % 200 == 0:
            print(folder.name, i, len(y), flush=True)
    folder.mkdir(parents=True, exist_ok=True)
    info = pack(folder, folder.name, R, C, stack, ids, K[0, 0], K[:2, 2], B)
    meta = dict(
        kind="stereo",
        name=folder.name,
        views=len(times),
        total=len(stamps),
        points=info["tracks"],
        obs=info["observations"],
        prefix=prefix,
        T_BS=T.tolist(),
        timestamps=times,
        gyro=gyro,
        stride=stride,
        frontend_s=time.perf_counter() - tic,
    )
    (folder / "frontend.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(
        folder.name,
        len(times),
        info["tracks"],
        info["observations"],
        round(meta["frontend_s"], 2),
        "s",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--mode", choices=["both", "vo", "gyro"], default="both")
    a = p.parse_args()
    if a.stride < 1:
        p.error("stride must be positive")
    with zipfile.ZipFile(a.archive) as z:
        marker = "mav0/cam0/sensor.yaml"
        (prefix,) = [n[: -len(marker)] for n in z.namelist() if n.endswith(marker)]
        for mode in ("vo", "gyro"):
            if a.mode in ("both", mode):
                run(z, prefix, a.out / (a.archive.stem + "-" + mode), mode == "gyro", a.stride)
