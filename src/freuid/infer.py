"""Run the full pipeline on a folder of images and write a submission CSV.

    python -m freuid.infer --config configs/default.yaml --runs runs --out submission.csv

Stage 0-A..D: every trained view x fold with multi-scale TTA, averaged per view.
Stage 1: fusion (runs/fuser.json, or rank averaging if absent).
Stage 2 (optional): the VLM judge re-scores documents in the uncertain band.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .data import DocumentDataset, letterbox, read_rgb
from .fusion import Fuser
from .stack import VIEW_ORDER
from .templates import TemplateBank
from .train import build_model, load_cfg, predict

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def list_images(folder: str | Path) -> pd.DataFrame:
    files = sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in IMG_EXT)
    return pd.DataFrame({"id": [p.stem for p in files], "path": [str(p) for p in files],
                         "label": -1, "doc_type": "unknown", "source": "test"})


def view_scores(cfg, runs: Path, df: pd.DataFrame, device, bank) -> dict[str, np.ndarray]:
    ds = DocumentDataset(df, bank, tuple(cfg["input_size"]), train=False)
    dl = DataLoader(ds, cfg["infer"]["batch_size"], shuffle=False, num_workers=cfg["train"]["workers"])
    scores = {}
    for view in VIEW_ORDER:
        ckpts = sorted((runs / view).glob("fold*/best.pt"))
        if not ckpts:
            continue
        acc = []
        for c in ckpts:
            state = torch.load(c, map_location="cpu", weights_only=False)
            model = build_model(cfg, view, pretrained=True, n_groups=len(bank))
            missing = model.load_state_dict(state["state"], strict=False)
            assert not missing.unexpected_keys, missing.unexpected_keys
            model.to(device)
            acc.append(predict(model, dl, device, tuple(cfg["infer"]["tta_scales"]), cfg["train"]["amp"]))
            del model
        scores[view] = np.mean(acc, 0)
        print(f"{view}: {len(ckpts)} folds")
    if not scores:
        raise FileNotFoundError(f"no checkpoints under {runs}")
    return scores


def apply_judge(cfg, df, fused, device):
    from .vlm_judge import VLMJudge

    v = cfg["infer"]["vlm"]
    lo, hi = np.quantile(fused, v["band"])
    idx = np.where((fused >= lo) & (fused <= hi))[0]
    judge = VLMJudge(cfg["vlm"]["model_id"], cfg["vlm"].get("adapter"), device=str(device))
    ranks = pd.Series(fused).rank(pct=True).to_numpy()
    explanations = [""] * len(df)
    for i in idx:
        img, _, _ = letterbox(read_rgb(df.at[i, "path"]), tuple(cfg["input_size"]))
        r = judge(img)
        ranks[i] = (1 - v["weight"]) * ranks[i] + v["weight"] * r["p_forged"]
        explanations[i] = r["evidence"]
    print(f"VLM judge re-scored {len(idx)} uncertain documents")
    return ranks, explanations


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--images", help="folder of test images (default: data.test_dir)")
    ap.add_argument("--out", default="submission.csv")
    ap.add_argument("--device")
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    cfg = load_cfg(a.config, a.set)
    device = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    runs = Path(a.runs)
    df = list_images(a.images or cfg["data"]["test_dir"])
    bank = TemplateBank(cfg["annotations"])
    scores = view_scores(cfg, runs, df, device, bank)
    fuser_path = runs / "fuser.json"
    fuser = Fuser.load(fuser_path) if fuser_path.exists() else Fuser(list(scores))
    missing = [v for v in fuser.views if v not in scores]
    if missing and fuser.coef is not None:
        raise FileNotFoundError(f"fuser.json expects views {missing} but no checkpoints were found")
    fuser.views = [v for v in fuser.views if v in scores]
    fused = fuser({v: scores[v] for v in fuser.views})
    out = pd.DataFrame({cfg["submission"]["id_col"]: df["id"]})
    if cfg["infer"]["vlm"]["enabled"]:
        fused, expl = apply_judge(cfg, df, fused, device)
        pd.DataFrame({"id": df["id"], "evidence": expl}).to_csv(Path(a.out).with_suffix(".explanations.csv"), index=False)
    out[cfg["submission"]["score_col"]] = fused
    out.to_csv(a.out, index=False)
    print(f"wrote {a.out} ({len(out)} rows)")


if __name__ == "__main__":
    main()
