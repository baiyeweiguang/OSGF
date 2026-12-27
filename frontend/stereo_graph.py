"""Pack contiguous tracks into the metric stereo graph format used by both solvers."""

import hashlib
import json

import numpy as np


def pack(root, name, R, C, stack, ids, f, center, B):
    N = len(R)
    count = list(map(len, stack))
    rootid = np.concatenate(ids)
    total = len(rootid)
    size = np.bincount(rootid, minlength=total).astype("i4")
    starts = np.flatnonzero(size >= 2)
    obs = np.concatenate(stack)
    del stack, ids
    lengths = size[starts]
    o = np.argsort(rootid, kind="stable")
    o = o[size[rootid[o]] >= 2]
    del rootid, size
    img = np.repeat(np.arange(N, dtype="i4"), count)[o]
    y = obs[o].astype("f8")
    del obs, o
    y = (y - center[[0, 1, 0]]) / f
    ends = np.cumsum(lengths)
    off = ends - lengths
    start = img[off]
    assert np.array_equal(img[ends - 1], start + lengths - 1)
    mid = off + lengths // 2
    # Middle observation gives the initial 3D position.
    z = B / (y[mid, 0] - y[mid, 2])
    X = np.c_[y[mid, :2], np.ones(len(mid))] * z[:, None]
    P = np.empty_like(X)
    for h in range(0, len(mid), 100000):
        sl = slice(h, h + 100000)
        t = img[mid[sl]]
        P[sl] = C[t] + np.einsum("nji,nj->ni", R[t], X[sl])
    assert np.isfinite(P).all()
    # Exclude tracks with a nonpositive initial depth or over 6 px initial disagreement.
    maxerr = np.empty(len(lengths))
    for h in range(0, len(lengths), 40000):
        sl = slice(h, h + 40000)
        sub = slice(off[sl][0], ends[sl][-1])
        t = img[sub]
        u = np.repeat(P[sl], lengths[sl], axis=0) - C[t]
        v = np.einsum("nij,nj->ni", R[t], u)
        e = np.max(abs((v[:, [0, 1, 0]] - [0, 0, B]) / v[:, 2:] - y[sub]), axis=1) * f
        e[v[:, 2] <= 0] = np.inf
        maxerr[sl] = np.maximum.reduceat(e, off[sl] - sub.start)
    good = maxerr <= 6.0
    dropped = int((~good).sum())
    y = y[np.repeat(good, lengths)]
    start = start[good]
    lengths = lengths[good]
    P = P[good]
    links = np.zeros(N + 1, dtype="i8")
    np.add.at(links, start, 1)
    np.add.at(links, start + lengths - 1, -1)
    crossing = np.cumsum(links)[: N - 1]
    assert crossing.min() >= 6
    # Preserve original per-track input order. Consecutive support is encoded by start and length.
    out = root / "graph.bin"
    with out.open("xb") as stream:
        np.array([N, len(P), len(y)], dtype="<i4").tofile(stream)
        np.array([B], dtype="<f8").tofile(stream)
        np.c_[R.reshape(N, 9), C].astype("<f8").tofile(stream)
        np.c_[start, lengths].astype("<i4").tofile(stream)
        P.astype("<f8").tofile(stream)
        y.astype("<f8").tofile(stream)
    _, sizes = np.unique(np.c_[start, lengths], axis=0, return_counts=True)
    info = dict(
        sequence=name,
        poses=N,
        stereo_matches=total,
        removed=dropped,
        tracks=len(P),
        observations=len(y),
        scalar_residuals=3 * len(y),
        min_across_edge=int(crossing.min()),
        mean_length=float(np.mean(lengths)),
        max_length=int(lengths.max()),
        groups=len(sizes),
        large_groups=int((sizes >= 32).sum()),
        large_tracks=int(sizes[sizes >= 32].sum()),
        per_length=np.bincount(lengths).tolist(),
        f=float(f),
        baseline=float(B),
        sha256=hashlib.sha256(out.read_bytes()).hexdigest(),
    )
    (root / "graph.json").write_text(json.dumps(info, indent=2) + "\n")
    return info
