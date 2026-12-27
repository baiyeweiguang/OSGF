"""No external data needed. Compare both assembly orders on a noisy visibility graph."""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

base = Path(__file__).resolve().parents[1]
rng = np.random.default_rng(27)
n, m = 12, 240
c = np.zeros((n, 9))
c[:, 3:6] = rng.normal(0, 0.4, (n, 3))
c[:, 6] = 600
p = rng.normal(size=(m, 3))
p[:, 2] -= 8
count = rng.integers(2, n + 1, m)
obs = np.concatenate([rng.choice(n, size=k, replace=False) for k in count])
ptr = np.r_[0, count.cumsum()]
q = p.repeat(count, axis=0) + c[obs, 3:6]
meas = -600 * q[:, :2] / q[:, 2:] + rng.normal(0, 1, (len(obs), 2))
order = rng.permutation(n)
parents = np.full(n, -1)
parents[order[1:]] = order[:-1]


def fixture(file, tree):
    with file.open("wb") as f:
        for x, dt in [
            ([n, m, len(obs)], "<i4"),
            (c, "<f8"),
            (p, "<f8"),
            (ptr, "<i4"),
            (obs, "<i4"),
            (meas, "<f8"),
            (order, "<i4"),
            (tree, "<i4"),
        ]:
            np.asarray(x, dtype=dt).tofile(f)


with tempfile.TemporaryDirectory(dir=os.environ.get("OSGF_BUILD_DIR", base / "build")) as d:
    folder = Path(d)
    graph = folder / "input.bin"
    fixture(graph, parents)

    def run(*args, expect=0):
        r = subprocess.run(
            [sys.executable, base / "solve.py", "bal", graph, "--steps", "3", "--width", "4", *args],
            text=True,
            capture_output=True,
        )
        if r.returncode != expect:
            raise RuntimeError(r.stdout + r.stderr)
        return r

    for threads in ("1", "2"):
        states = []
        for mode in ("track", "row"):
            out = folder / (mode + threads + ".bin")
            r = run("--threads", threads, "--assembly", mode, "--out", out)
            rows = [s.split() for s in r.stdout.splitlines()]
            assert rows[-1][0] == "end" and float(rows[-1][1]) < float(rows[0][5])
            states.append(np.fromfile(out, dtype="<f8", offset=36))
        np.testing.assert_allclose(*states, rtol=1e-10, atol=1e-10)
        print(threads, "threads, max parameter gap", np.max(np.abs(states[0] - states[1])))
        fast = run("--threads", threads, "--assembly", "implicit")
        default = run("--threads", threads)

        def trace(result):
            return [float(x.split()[2]) for x in result.stdout.splitlines() if x.startswith("step ")]

        costs = trace(fast)
        assert len(costs) == 3 and all(v <= u for u, v in zip(costs, costs[1:]))
        assert costs[-1] < float(fast.stdout.splitlines()[0].split()[5])
        np.testing.assert_allclose(costs, trace(default), rtol=1e-10)
    assert "exceeds target" in run("--target-sse", "0", expect=2).stderr
    assert "step " not in run("--target-sse", "1e10").stdout
    assert "new output" in run("--out", graph, expect=2).stderr
    assert "width" in run("--width", "0", expect=2).stderr
    bad = parents.copy()
    bad[order[1]] = order[1]
    fixture(graph, bad)
    assert "invalid camera tree" in run(expect=1).stderr
    print("Target, output, width and tree checks passed")
