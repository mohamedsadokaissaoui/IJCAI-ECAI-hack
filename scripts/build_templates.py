"""Build one clean template per document group for the template-difference view.

For each group in annotations/type_fields.json, genuine training images are registered onto
a reference image of the group (ORB + RANSAC) and median-averaged, then letterboxed to the
model input size. Output: runs/templates.npz with ``templates`` (G,3,H,W) in [0,1].

    python scripts/build_templates.py --config configs/default.yaml --per-group 64
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from freuid.align import register  # noqa: E402
from freuid.data import letterbox, load_training_table, read_rgb  # noqa: E402
from freuid.templates import TemplateBank  # noqa: E402
from freuid.train import load_cfg  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--per-group", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    cfg = load_cfg(a.config)
    bank = TemplateBank(cfg["annotations"])
    df = load_training_table(cfg)
    df = df[df["label"] == 0]
    rng = np.random.default_rng(a.seed)
    H, W = cfg["input_size"]
    out = np.zeros((len(bank), 3, H, W), np.float32)
    by_group: dict[str, list[str]] = {g: [] for g in bank.names}
    for p in df["path"].sample(frac=1, random_state=a.seed):
        if all(len(v) >= a.per_group for v in by_group.values()):
            break
        img = read_rgb(p)
        g = bank.match(img.shape[1], img.shape[0])
        if g is not None and len(by_group[g]) < a.per_group:
            by_group[g].append(p)
    for gi, g in enumerate(bank.names):
        paths = by_group[g]
        if not paths:
            print(f"{g}: no genuine images found, template left empty")
            continue
        ref = read_rgb(paths[0])
        stack = [ref]
        for p in paths[1:]:
            warped, ok = register(read_rgb(p), ref)
            if ok:
                stack.append(warped)
        med = np.median(np.stack(stack), 0).astype(np.uint8)
        lb, _, _ = letterbox(med, (H, W))
        out[gi] = lb.transpose(2, 0, 1) / 255.0
        print(f"{g}: {len(stack)}/{len(paths)} images registered")
    dst = Path(cfg["templates_npz"])
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dst, templates=out, groups=np.array(bank.names))
    print(f"wrote {dst}")


if __name__ == "__main__":
    main()
