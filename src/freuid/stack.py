"""Fit the fusion stage on out-of-fold logits and write the results tables.

    python -m freuid.stack --runs runs

Reads runs/<view>/fold*/oof.csv, fits runs/fuser.json, writes runs/results.md with
per-view, fused and per-document-type scores (lower is better).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .fusion import Fuser
from .metric import freuid_score

VIEW_ORDER = ["global", "forensic", "region", "diff"]


def load_oof(runs: Path) -> pd.DataFrame:
    merged = None
    for view in VIEW_ORDER:
        files = sorted((runs / view).glob("fold*/oof.csv"))
        if not files:
            continue
        d = pd.concat([pd.read_csv(f) for f in files]).rename(columns={"logit": view})
        d["id"] = d["id"].astype(str)
        merged = d if merged is None else merged.merge(d[["id", view]], on="id", how="inner")
    if merged is None:
        raise FileNotFoundError(f"no oof.csv under {runs}")
    return merged


def _fmt(m):
    return f"{m['score']:.4f} | {m['audet']:.4f} | {m['apcer_at_1bpcer']:.4f}"


def report(oof: pd.DataFrame, views: list[str]) -> str:
    y = oof["label"].to_numpy()
    lines = ["| model | score | AuDET | APCER@1%BPCER |", "|---|---|---|---|"]
    cum = []
    for v in views:
        cum.append(v)
        lines.append(f"| {v} alone | {_fmt(freuid_score(y, oof[v]))} |")
        if len(cum) > 1:
            f = Fuser(cum).fit({c: oof[c] for c in cum}, y)
            lines.append(f"| fused: {' + '.join(cum)} | {_fmt(freuid_score(y, f({c: oof[c] for c in cum})))} |")
    lines += ["", "Per document type (fused):", "", "| doc_type | n | score |", "|---|---|---|"]
    for t, g in oof.groupby("doc_type"):
        yy = g["label"].to_numpy()
        if len(np.unique(yy)) == 2:
            lines.append(f"| {t} | {len(g)} | {freuid_score(yy, g['fused'])['score']:.4f} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    a = ap.parse_args()
    runs = Path(a.runs)
    oof = load_oof(runs)
    views = [v for v in VIEW_ORDER if v in oof]
    y = oof["label"].to_numpy()
    fuser = Fuser(views).fit({v: oof[v] for v in views}, y) if len(views) > 1 else Fuser(views)
    oof["fused"] = fuser({v: oof[v] for v in views}) if len(views) > 1 else oof[views[0]]
    fuser.save(runs / "fuser.json")
    oof.to_csv(runs / "oof_fused.csv", index=False)
    md = report(oof, views)
    (runs / "results.md").write_text(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
