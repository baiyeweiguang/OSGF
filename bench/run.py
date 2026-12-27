"""Run one OSGF and one Ceres solve sequentially on each folder and verify both exported states."""

import argparse
import csv
import json
import math
import os
import subprocess
import sys
from pathlib import Path

for k in ["OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"]:
    os.environ[k] = "1"
import numpy as np
from verify import close, require, verify_graph

base = Path(__file__).resolve().parents[1]
build = Path(os.environ.get("OSGF_BUILD_DIR", base / "build"))
sys.path.insert(0, str(base / "tools"))
import prepare_bal


def run(folder, out):
    folder = folder.resolve()
    meta = folder / "frontend.json"
    info = json.loads(meta.read_text()) if meta.exists() else {}
    stereo = info.get("kind", "bal" if (folder / "graph.txt").exists() else "stereo") == "stereo"
    name = folder.name
    model = "stereo" if stereo else "bal"
    graph = folder / "graph.bin"
    raw = graph if stereo else folder / "graph.txt"
    if not stereo and not graph.exists():
        prepare_bal.load(raw)
    require(graph.is_file() and raw.is_file(), f"missing data in {folder}")
    out.mkdir(parents=True)
    env = dict(
        os.environ, OMP_NUM_THREADS="2", OMP_THREAD_LIMIT="2", OMP_DYNAMIC="FALSE", OSG_ASSEMBLY="auto"
    )
    for key in ("OSG_TARGET_SSE", "OSG_SOLUTION"):
        env.pop(key, None)

    def launch(args, stem, vars):
        with (out / (stem + ".log")).open("w") as f, (out / (stem + ".err")).open("w") as e:
            subprocess.run(args, env=vars, stdout=f, stderr=e, check=True)

    opt = ["8", "1e-6"] if stereo else ["8", "8"]
    launch(
        [build / ("osgf_" + model), graph, *opt], "osgf", dict(env, OSG_SOLUTION=str(out / "osgf.bin"))
    )
    if stereo:
        args = [raw, "6", out / "ceres.bin"]
    else:
        args = [
            raw,
            "ceres",
            "8",
            out / "ceres.bin",
            str(json.loads((folder / "graph.json").read_text())["root"]),
        ]
    launch([build / ("ceres_" + model), *args], "ceres", env)
    q, a, b, centers = verify_graph(out, raw, stereo)
    np.savez(out / "centers.npz", **centers)
    lines = [x.split() for x in (out / "osgf.log").read_text().splitlines()]
    initial = float(lines[0][1 if stereo else 5])
    histories = {"osgf": [(0, initial, 0.0 if stereo else float(lines[0][6]))]}
    for x in lines:
        if x[0] in ("step", "checkpoint"):
            histories["osgf"].append((int(x[1]), float(x[2]), float(x[4 if stereo else 3])))
    with (out / "ceres.log").open() as f:
        histories["ceres"] = [
            (int(r["iteration"]), float(r["sse"]), float(r["wall_s"])) for r in csv.DictReader(f)
        ]
    target = max(a, b) * 1.00000001
    stats = dict(
        graph=name,
        kind=model,
        cameras=len(centers["initial"]),
        observations=q,
        initial_sse=initial,
        common_sse=target,
        frontend_s=info.get("frontend_s"),
    )
    trace = []
    for method, h in histories.items():
        close(initial, h[0][1], "initial cost")
        require(
            all(i[1] >= j[1] and i[2] <= j[2] for i, j in zip(h, h[1:])),
            method + " nonmonotonic history",
        )
        cost = a if method == "osgf" else b
        close(cost, h[-1][1], method + " endpoint")
        stats[method + "_sse"] = cost
        stats[method + "_rmse"] = math.sqrt(cost / q)
        stats[method + "_end_s"] = h[-1][2]
        stats[method + "_steps"] = h[-1][0]
        hit = next((x for x in h if x[1] <= target), None)
        if hit is None:
            raise ValueError("no common checkpoint")
        stats[method + "_hit_step"] = hit[0]
        stats[method + "_hit_s"] = hit[2]
        trace.extend(dict(graph=name, method=method, step=i, sse=e, wall_s=t) for i, e, t in h)
    print(name, "verified SSE", initial, a, b, flush=True)
    return stats, trace


def write(file, rows):
    with file.open("x") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("folders", nargs="+", type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True)
    summary = []
    trace = []
    for folder in a.folders:
        stats, h = run(folder, a.out / folder.name)
        summary.append(stats)
        trace.extend(h)
    write(a.out / "summary.csv", summary)
    write(a.out / "trace.csv", trace)
