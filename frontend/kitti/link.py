"""One-to-one temporal association followed by construction of a single connected stereo BA input."""

import sys
from pathlib import Path

import numpy as np

from frontend import calibration, frame_count, sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stereo_graph import pack


def link(root):
    N = frame_count(root)
    f, center, B = calibration(root)
    R = np.empty((N, 3, 3))
    C = np.zeros((N, 3))
    R[0] = np.eye(3)

    def load(i):
        return np.load(root / "features" / ("%06d.npy" % i))

    p = load(0)
    active = np.arange(len(p), dtype=np.int32)
    first = 0
    stack = []
    ids = []
    cross = []
    for i in range(N):
        stack.append(p[:, :3].copy())
        ids.append(active)
        if i == N - 1:
            break
        q = load(i + 1)
        first += len(p)
        future = np.arange(first, first + len(q), dtype=np.int32)
        edge = np.load(root / "edges" / ("%06d.npy" % i))
        R[i + 1] = edge[:3, :3] @ R[i]
        C[i + 1] = C[i] - R[i + 1].T @ edge[:3, 3]
        a = edge[3:, 0].astype(int)
        b = edge[3:, 1].astype(int)
        future[b] = active[a]
        cross.append(len(a))
        active = future
        p = q
    assert min(cross) > 0
    print(pack(root, sequence(root), R, C, stack, ids, f, center, B), flush=True)


if __name__ == "__main__":
    link(Path(sys.argv[1]))
