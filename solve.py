#!/usr/bin/env python3
"""Run Observation-Space Galerkin Flow (OSGF) on one prepared KITTI or BAL graph."""

import argparse
import math
import os
import subprocess
from pathlib import Path

root = Path(os.environ.get("OSGF_BUILD_DIR", Path(__file__).resolve().parent / "build"))
p = argparse.ArgumentParser(description=__doc__)
p.add_argument("kind", choices=["bal", "stereo", "kitti"])
p.add_argument("graph", type=Path)
p.add_argument("--out", type=Path, help="optional output file for the verified camera and point state")
p.add_argument("--threads", type=int, default=2)
p.add_argument(
    "--assembly",
    choices=["auto", "implicit", "track", "row"],
    default=None,
    help="BAL adaptive (default), implicit Schur or explicit track/row",
)
p.add_argument("--steps", type=int, default=8, help="BAL outer-step budget")
p.add_argument(
    "--width", type=int, default=None, help="KITTI window size or explicit BAL aggregate size"
)
p.add_argument("--eps", type=float, default=1e-6, help="KITTI stopping estimate")
p.add_argument(
    "--target-sse",
    type=float,
    help="stop when the verified SSE is at most this value (exit 2 if missed)",
)
a = p.parse_args()
if not a.graph.is_file():
    p.error("missing input")
if a.width is not None and not 2 <= a.width <= 64:
    p.error("width must be 2..64")
if a.steps < 1:
    p.error("steps must be positive")
if not math.isfinite(a.eps) or a.eps <= 0:
    p.error("invalid eps")
if not 1 <= a.threads <= 256:
    p.error("invalid thread count")
if a.out and (a.out.exists() or a.out.resolve() == a.graph.resolve()):
    p.error("select a new output file")
env = {
    **os.environ,
    "OMP_NUM_THREADS": str(a.threads),
    "OMP_DYNAMIC": "FALSE",
    "OMP_THREAD_LIMIT": str(a.threads),
    "OPENBLAS_NUM_THREADS": "1",
}
if a.kind != "bal" and a.assembly is not None:
    p.error("assembly is BAL only")
env["OSG_ASSEMBLY"] = a.assembly or "auto"
env.pop("OSG_SOLUTION", None)
env.pop("OSG_TARGET_SSE", None)
if a.target_sse is not None:
    if not math.isfinite(a.target_sse) or a.target_sse < 0:
        p.error("invalid target")
    env["OSG_TARGET_SSE"] = str(a.target_sse)
if a.out:
    a.out.parent.mkdir(parents=True, exist_ok=True)
    env["OSG_SOLUTION"] = str(a.out.resolve())
if a.kind != "bal":
    cmd = [root / "osgf_stereo", a.graph, a.width or 8, a.eps]
else:
    cmd = [root / "osgf_bal", a.graph, a.steps, a.width or 8]
if not cmd[0].is_file():
    p.error("build first with CMake")
raise SystemExit(subprocess.run(list(map(str, cmd)), env=env).returncode)
