"""Reconstruct the original objective independently from exported states."""

import json
import math
import struct

import numpy as np
from scipy.spatial.transform import Rotation


def require(test, msg):
    if not test:
        raise ValueError(msg)


def close(a, b, what):
    require(math.isfinite(a) and math.isclose(a, b, rel_tol=2e-8, abs_tol=1e-10), f"{what}: {a} vs {b}")


def verify_graph(root, raw, stereo):
    with raw.open("rb") as f:
        if stereo:
            n, m, q = struct.unpack("<3i", f.read(12))
            (baseline,) = struct.unpack("<d", f.read(8))
            ini = np.fromfile(f, "<f8", 12 * n).reshape(n, 12)
            tracks = np.fromfile(f, "<i4", 2 * m).reshape(m, 2)
            offset = np.r_[0, tracks[:, 1].cumsum()]
            require(offset[-1] == q, "stereo counts")
            f.seek(24 * m, 1)
            obs = np.fromfile(f, "<f8", 3 * q).reshape(q, 3)
            require(not f.read(1), "extra stereo bytes")
            fixed = 0
        else:
            n, m, q = map(int, f.readline().split())
            obs = np.loadtxt(f, dtype=float, max_rows=q, ndmin=2)
            require(obs.shape == (q, 4), "BAL observation count")
            c0 = np.loadtxt(f, dtype=float, max_rows=9 * n).reshape(n, 9)
            meta = json.loads(raw.with_suffix(".json").read_text())
            require([n, m, q] == [meta["cams"], meta["pts"], meta["obs"]], "BAL counts")
            fixed = meta["root"]
            r = Rotation.from_rotvec(c0[:, :3]).as_matrix()
            ini = np.c_[r.reshape(n, 9), -np.einsum("nji,nj->ni", r, c0[:, 3:6])]
            baseline = 0.0

    def verify(c, p):
        require(np.isfinite(c).all() and np.isfinite(p).all(), "non-finite solution")
        rot = c[:, :9].reshape(-1, 3, 3)
        require(
            np.max(abs(rot @ rot.transpose(0, 2, 1) - np.eye(3))) < 1e-8
            and np.min(np.linalg.det(rot)) > 0.99999999,
            "non-rotation",
        )
        require(np.allclose(ini[fixed], c[fixed, :12], atol=1e-8, rtol=1e-10), "fixed root moved")
        total = 0.0
        for i in range(0, q, 60000):
            t = obs[i : i + 60000]
            if stereo:
                rows = np.arange(i, i + len(t))
                j = np.searchsorted(offset, rows, side="right") - 1
                a = tracks[j, 0] + rows - offset[j]
            else:
                a, j = t[:, :2].astype(int).T
            x = np.einsum("ijk,ik->ij", rot[a], p[j] - c[a, 9:12])
            if stereo:
                require(x[:, 2].min() > 0, "stereo visibility")
                y = x[:, [0, 1, 0]]
                y[:, 2] -= baseline
                error = y / x[:, 2:] - t
            else:
                u = -x[:, :2] / x[:, 2:]
                r2 = np.square(u).sum(1)
                scale = c[a, 12] * (1 + r2 * (c[a, 13] + r2 * c[a, 14]))
                error = scale[:, None] * u - t[:, 2:]
            total += float(np.square(error).sum())
        return total

    with (root / "osgf.bin").open("rb") as f:
        sig, kind, nc, npnt, b, reported = struct.unpack("<8sIIIdd", f.read(36))
        require(
            (sig, kind, nc, npnt, b) == (b"OSGBA01\0", 1 if stereo else 2, n, m, baseline),
            "invalid OSG solution header",
        )
        c = np.fromfile(f, "<f8", 15 * n).reshape(n, 15)
        p = np.fromfile(f, "<f8", 3 * m).reshape(m, 3)
        require(not f.read(1), "extra OSG bytes")
    osg = verify(c, p)
    close(osg, reported, "OSGF exported state")
    osg_centers = c[:, 9:12].copy()
    state = np.fromfile(root / "ceres.bin", "<f8")
    width = 12 if stereo else 9
    c = state[: width * n].reshape(n, width)
    if not stereo:
        r = Rotation.from_rotvec(c[:, :3]).as_matrix()
        c = np.c_[r.reshape(n, 9), -np.einsum("nji,nj->ni", r, c[:, 3:6]), c[:, 6:]]
    cer = verify(c, state[width * n :].reshape(m, 3))
    return q, osg, cer, dict(initial=ini[:, 9:12], osgf=osg_centers, ceres=c[:, 9:12])
