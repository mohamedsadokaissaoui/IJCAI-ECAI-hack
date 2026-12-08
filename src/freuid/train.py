"""Train one view on one fold.

    python -m freuid.train --config configs/default.yaml --view global --fold 0

Writes runs/<view>/fold<k>/best.pt (trainable weights only) and oof.csv (validation logits).
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, get_worker_info

from .attacks import AttackFactory
from .data import DocumentDataset, load_training_table, make_folds
from .losses import focal_bce, low_fpr_ranking, patch_localisation
from .metric import freuid_score
from .models import build_view
from .models.heads import patch_targets
from .templates import TemplateBank


def load_cfg(path: str, overrides: list[str] | None = None) -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    for o in overrides or []:  # key.sub=value
        k, v = o.split("=", 1)
        d = cfg
        *parents, last = k.split(".")
        for p in parents:
            d = d.setdefault(p, {})
        d[last] = yaml.safe_load(v)
    return cfg


def _worker_init(_):
    info = get_worker_info()
    ds = info.dataset
    seed = (torch.initial_seed() + info.id) % 2**32
    ds.rng = np.random.default_rng(seed)
    if ds.factory is not None:
        ds.factory.rng = np.random.default_rng(seed + 1)


def to_device(batch, device):
    return {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}


def load_templates(cfg, n_groups):
    p = Path(cfg.get("templates_npz", ""))
    if p.is_file():
        z = np.load(p)
        return torch.from_numpy(z["templates"]).float()
    return None


def build_model(cfg, view, pretrained=True, n_groups=0):
    model = build_view(view, cfg["views"][view], pretrained=pretrained, img_size=cfg["input_size"])
    if view == "diff":
        t = load_templates(cfg, n_groups)
        if t is not None:
            model.set_templates(t)
    return model


def trainable_state(model) -> dict:
    names = {n for n, p in model.named_parameters() if p.requires_grad}
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if k in names}


def compute_loss(out, batch, tcfg):
    y = batch["label"]
    loss = focal_bce(out["logit"], y, gamma=tcfg["focal_gamma"])
    loss = loss + tcfg["w_rank"] * low_fpr_ranking(out["logit"], y, tcfg["max_fpr"])
    if tcfg["w_patch"] > 0:
        known = batch["mask_known"]
        if "patch_targets" in out:
            pv = out["patch_valid"] & known[:, None]
            if pv.any():
                loss = loss + tcfg["w_patch"] * F.binary_cross_entropy_with_logits(
                    out["patch_logits"][pv], out["patch_targets"][pv])
        elif out.get("grid") is not None:
            tgt = patch_targets(batch["mask"], out["grid"])
            if tgt.shape[1] == out["patch_logits"].shape[1]:
                loss = loss + tcfg["w_patch"] * patch_localisation(out["patch_logits"], tgt, known)
    return loss


@torch.no_grad()
def predict(model, loader, device, scales=(1.0,), amp=False) -> np.ndarray:
    model.eval()
    logits = []
    for batch in loader:
        batch = to_device(batch, device)
        acc = 0.0
        for s in scales:
            b = dict(batch)
            if s != 1.0:
                H, W = batch["image"].shape[-2:]
                size = (int(round(H * s)), int(round(W * s)))
                b["image"] = F.interpolate(batch["image"], size=size, mode="bilinear", align_corners=False)
                b["boxes"] = batch["boxes"] * s
                b.pop("mask", None)
            with torch.autocast(device_type=device.type, enabled=amp and device.type == "cuda"):
                acc = acc + model(b)["logit"].float()
        logits.append((acc / len(scales)).cpu())
    return torch.cat(logits).numpy()


def run(cfg: dict, view: str, fold: int, out_dir: str | Path, pretrained: bool = True,
        max_steps: int | None = None, device: str | None = None) -> dict:
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(cfg["cv"]["seed"] + fold)
    out_dir = Path(out_dir) / view / f"fold{fold}"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = make_folds(load_training_table(cfg), cfg["cv"]["scheme"], cfg["cv"]["n_folds"], cfg["cv"]["seed"])
    tr, va = df[df.fold != fold], df[df.fold == fold]
    bank = TemplateBank(cfg["annotations"])
    a = cfg["attacks"]
    factory = AttackFactory(a["families"], exclude=set(a.get("exclude") or []), seed=cfg["cv"]["seed"] + fold)
    size = tuple(cfg["input_size"])
    t = cfg["train"]
    ds_tr = DocumentDataset(tr, bank, size, factory, a["p_attack"], train=True, seed=fold)
    ds_va = DocumentDataset(va, bank, size, train=False)
    kw = dict(num_workers=t["workers"], pin_memory=device.type == "cuda", worker_init_fn=_worker_init if t["workers"] else None)
    dl_tr = DataLoader(ds_tr, t["batch_size"], shuffle=True, drop_last=len(ds_tr) > t["batch_size"], **kw)
    dl_va = DataLoader(ds_va, t["batch_size"], shuffle=False, **kw)

    model = build_model(cfg, view, pretrained, len(bank)).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=t["lr"], weight_decay=t["weight_decay"])
    total = max(1, (max_steps or t["epochs"] * len(dl_tr)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, total // 20)) *
                                              0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    scaler = torch.amp.GradScaler(enabled=t["amp"] and device.type == "cuda")

    best, history, step = None, [], 0
    for epoch in range(t["epochs"]):
        model.train()
        t0, run_loss = time.time(), 0.0
        for batch in dl_tr:
            batch = to_device(batch, device)
            with torch.autocast(device_type=device.type, enabled=t["amp"] and device.type == "cuda"):
                out = model(batch)
            loss = compute_loss({k: (v.float() if torch.is_tensor(v) and v.is_floating_point() else v)
                                 for k, v in out.items()}, batch, t)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            run_loss += float(loss.detach())
            step += 1
            if max_steps and step >= max_steps:
                break
        logits = predict(model, dl_va, device, amp=t["amp"])
        y = va["label"].to_numpy()
        m = freuid_score(y, logits) if len(np.unique(y)) == 2 else {"score": float("nan")}
        m.update(epoch=epoch, loss=run_loss / max(1, len(dl_tr)), sec=round(time.time() - t0, 1))
        history.append(m)
        print(json.dumps(m))
        if best is None or not (m["score"] >= best["score"]):  # lower is better; NaN never replaces
            best = m
            torch.save({"view": view, "fold": fold, "state": trainable_state(model), "cfg": cfg}, out_dir / "best.pt")
            oof = va[["id", "label", "doc_type", "source", "fold"]].copy()
            oof["logit"] = logits
            oof.to_csv(out_dir / "oof.csv", index=False)
        if max_steps and step >= max_steps:
            break
    (out_dir / "history.json").write_text(json.dumps(history, indent=2))
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--view", required=True, choices=["global", "forensic", "region", "diff"])
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--out", default="runs")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--max-steps", type=int)
    ap.add_argument("--device")
    ap.add_argument("--set", nargs="*", default=[], help="config overrides, e.g. train.epochs=2")
    a = ap.parse_args()
    cfg = load_cfg(a.config, a.set)
    print(run(cfg, a.view, a.fold, a.out, not a.no_pretrained, a.max_steps, a.device))


if __name__ == "__main__":
    main()
