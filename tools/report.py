"""Rebuild the paired tables from archived traces and verified final costs."""

import csv
import math
import statistics
from pathlib import Path

from fetch_bal import manifest

root = Path(__file__).resolve().parents[1]
results = root / "results"
sources = manifest()
names = {"02": "KITTI 02", "stereo": "合成双目 10k"}
methods = ("osgf", "ceres")


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def method(row):
    m = row["method"].lower()
    return "osgf" if m == "fast" else m


def collect(suite):
    folder = results / suite
    visual = suite in ("sfm", "euroc")
    summary = read(folder / "summary.csv")
    trajectory = {x["graph"]: x for x in read(folder / "trajectory.csv")} if visual else {}
    trace = read(folder / "trace.csv")
    for g in dict.fromkeys(x["graph"] for x in summary):
        subset = [x for x in summary if x["graph"] == g]
        if visual:
            raw = subset[0]
            obs = int(raw["observations"])
            final = {k: float(raw[k + "_sse"]) for k in methods}
            front = float(raw["frontend_s"])
        else:
            raw = {method(x): x for x in subset}
            obs = int(raw["osgf"]["obs"])
            final = {k: float(raw[k]["verified_sse"]) for k in methods}
            front = None
        target = max(final.values()) * 1.00000001
        label = (
            sources[g][0].capitalize() + " " + g.partition("-")[0] if g in sources else names.get(g, g)
        )
        unit = (
            "normalized" if g in names or suite == "euroc" else "virtual_px" if suite == "sfm" else "px"
        )
        row = dict(
            suite=suite,
            graph=g,
            label=label,
            observations=obs,
            unit=unit,
            target_sse=target,
            target_rmse=math.sqrt(target / obs),
            frontend_s=front,
        )
        for k in methods:
            checks = [
                (int(x["step"]), float(x["wall_s"]), float(x["sse"]))
                for x in trace
                if x["graph"] == g and method(x) == k
            ]
            if not math.isclose(checks[-1][2], final[k], rel_tol=2e-8) or any(
                a[1] > b[1] or a[2] < b[2] for a, b in zip(checks, checks[1:])
            ):
                raise ValueError((g, k, "trace"))
            i, t, _ = next(x for x in checks if x[2] <= target)
            row[k + "_step"] = i
            row[k + "_hit_s"] = t
            row[k + "_end_s"] = checks[-1][1]
            row[k + "_sse"] = final[k]
            row[k + "_rmse"] = math.sqrt(final[k] / obs)
        row["speedup"] = row["ceres_hit_s"] / row["osgf_hit_s"]
        row["end_ratio"] = row["ceres_end_s"] / row["osgf_end_s"]
        row["with_frontend_ratio"] = (
            (front + row["ceres_end_s"]) / (front + row["osgf_end_s"]) if visual else None
        )
        yield row, trajectory.get(g)


def performance(rows):
    lines = [
        "| 数据 | 观测数 | 目标 RMSE | 达标秒 O / C | 加速 | 末步秒 O / C | 末步 RMSE O / C |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r, _ in rows:
        p = 9 if r["unit"] == "normalized" else 6

        def pair(field, n=4, r=r):
            return " / ".join(f"{r[k + '_' + field]:.{n}f}" for k in methods)

        lines.append(
            f"| {r['label']} | {r['observations']:,} | {r['target_rmse']:.{p}f} | {pair('hit_s')} | {r['speedup']:.2f}× | {pair('end_s')} | {pair('rmse', p)} |"
        )
    return "\n".join(lines)


def poses(rows, unit):
    lines = [
        f"| 数据 | 使用帧 / 总帧 | 有参考帧 | 三维点 | 前端秒 | 初值 {unit} | OSGF {unit} | Ceres {unit} | 含前端比值 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r, t in rows:
        errors = " | ".join(f"{float(t[k]):.6f}" for k in ("initial", *methods))
        lines.append(
            f"| {r['label']} | {t['views']} / {t['total']} | {t['matched']} | {int(t['points']):,} | {r['frontend_s']:.3f} | {errors} | {r['with_frontend_ratio']:.4f}× |"
        )
    return "\n".join(lines)


def main():
    dev = list(collect("development"))
    hold = list(collect("holdout"))
    sfm = list(collect("sfm"))
    mav = list(collect("euroc"))
    bal = [x for x in dev if x[0]["graph"] in sources]
    stereo = [x for x in dev if x[0]["graph"] in names]
    all_rows = bal + hold + stereo + sfm + mav
    if len(all_rows) != len(dev + hold + sfm + mav) or len(bal + hold) != len(sources):
        raise ValueError("missing graph")
    with (results / "comparison.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=all_rows[0][0], lineterminator="\n")
        w.writeheader()
        w.writerows(x[0] for x in all_rows)
    path = root / "README.md"
    txt = path.read_text()
    for label, rows in [
        ("bal", bal),
        ("holdout", hold),
        ("stereo", stereo),
        ("sfm", sfm),
        ("euroc", mav),
    ]:
        start = "<!-- " + label + " -->"
        end = "<!-- /" + label + " -->"
        table = performance(rows)
        if label in ("sfm", "euroc"):
            table += "\n\n" + poses(rows, "%" if label == "sfm" else "m")
        i = txt.index(start) + len(start)
        txt = txt[:i] + "\n" + table + "\n" + txt[txt.index(end, i) :]
    path.write_text(txt)
    for name, rows in [("BAL", bal + hold), ("holdout", hold), ("SfM", sfm), ("EuRoC", mav)]:
        ratios = [x[0]["speedup"] for x in rows]
        print(
            name,
            "min/geomean/max",
            min(ratios),
            statistics.geometric_mean(ratios),
            max(ratios),
            "end geomean",
            statistics.geometric_mean(x[0]["end_ratio"] for x in rows),
        )


if __name__ == "__main__":
    main()
