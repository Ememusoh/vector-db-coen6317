"""Pooled vs per-selectivity lambda: what a stricter planner costs.

The default planner calibrates one lambda so that mean recall over all queries
reaches the target; individual (label scheme, selectivity) groups can fall
below it. With --per-bucket the planner calibrates one lambda per selectivity
level instead. Both are trained on the validation sweeps and scored by lookup
on the test sweeps (as in matched_recall.py), at target 0.95 with the live
margin of 0.005.

Writes results/strict_planner.csv.
Usage: python scripts/strict_planner.py [--datasets sift gist ...]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vdb.data import datasets  # noqa: E402
from vdb.planner import CoarseStats, LagrangianPlanner  # noqa: E402
from vdb.planner.data import load_split, matrices  # noqa: E402


def run_dataset(ds, target, margin):
    base, queries, _ = datasets.load(ds, mmap=False)
    centroids = CoarseStats.build_centroids(base)
    schemes = datasets.schemes(ds)
    stats = {s: CoarseStats.for_scheme(ds, s, base, centroids) for s in schemes}
    Xv, tv, mv = load_split(ds, schemes, "val", queries, stats)
    Xt, tt, mt = load_split(ds, schemes, "test", queries, stats)
    rec, lat, configs = matrices(tt, len(mt))
    col = {c: j for j, c in enumerate(configs)}
    rows = np.arange(len(mt))
    out = []
    for name, per_bucket in (("pooled", False), ("per_selectivity", True)):
        m = LagrangianPlanner(target=target, margin=margin, per_bucket=per_bucket).fit(Xv, tv, mv.query_id.to_numpy())
        j = np.array([col[m.configs[i]] for i in m.choose_batch(Xt)])
        r, t = rec[rows, j], lat[rows, j]
        g = pd.DataFrame({"scheme": mt.scheme.to_numpy(), "sel": mt.selectivity.to_numpy(), "r": r})
        out.append(dict(dataset=ds, planner=name, recall=r.mean(), mean_ms=t.mean(),
                        worst_selectivity=g.groupby("sel").r.mean().min(),
                        worst_group=g.groupby(["scheme", "sel"]).r.mean().min()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=None)
    ap.add_argument("--target", type=float, default=0.95)
    ap.add_argument("--margin", type=float, default=0.005)
    args = ap.parse_args()
    dsets = args.datasets or [d for d in ("sift", "gist", "glove", "deep", "yfcc")
                              if (ROOT / "results" / "raw" / f"{d}_planner_test.parquet").exists()]
    rows = [r for ds in dsets for r in run_dataset(ds, args.target, args.margin)]
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results" / "strict_planner.csv", index=False)
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
