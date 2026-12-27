"""Fetch one or more published BAL inputs and verify the compressed files before unpacking."""

import argparse
import bz2
import csv
import hashlib
import json
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen

results = Path(__file__).resolve().parents[1] / "results"
groups = {93: "final", 4585: "final", 1197: "ladybug", 356: "dubrovnik", 427: "venice", 1778: "venice"}


def manifest():
    with (results / "development" / "inputs.csv").open() as f:
        rows = list(csv.DictReader(f))
    with (results / "holdout" / "order.txt").open() as f:
        for line in f:
            group, graph, _ = line.split()
            groups[int(graph.split("-")[0])] = group
    with (results / "holdout" / "inputs.jsonl").open() as f:
        rows.extend(json.loads(line) for line in f)
    return {Path(r["path"]).stem: (groups[int(r["cams"])], r["sha256"]) for r in rows}


def fetch(folder, graph, source):
    group, digest = source
    url = f"https://grail.cs.washington.edu/projects/bal/data/{group}/problem-{graph}-pre.txt.bz2"
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / "graph.txt"
    if target.exists():
        raise FileExistsError(target)
    print(url, flush=True)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        archive = Path(tmp) / "raw.bz2"
        h = hashlib.sha256()
        with urlopen(url, timeout=120) as src, archive.open("wb") as dest:
            while chunk := src.read(1 << 20):
                dest.write(chunk)
                h.update(chunk)
        if h.hexdigest() != digest:
            raise ValueError("BAL SHA-256 mismatch")
        with bz2.open(archive) as src, (Path(tmp) / "raw.txt").open("wb") as dest:
            shutil.copyfileobj(src, dest)
        (Path(tmp) / "raw.txt").rename(target)


if __name__ == "__main__":
    graphs = manifest()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("names", choices=[*graphs, "all"], nargs="+")
    a = p.parse_args()
    for graph in graphs if "all" in a.names else a.names:
        fetch(a.out / graph, graph, graphs[graph])
