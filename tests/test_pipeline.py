"""End-to-end smoke test on synthetic documents: every view trains, fusion fits, inference writes a CSV."""
import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader

from freuid import infer, stack
from freuid.attacks import AttackFactory
from freuid.data import DocumentDataset, load_training_table, make_folds
from freuid.models import build_view
from freuid.templates import TemplateBank
from freuid.train import compute_loss, run


def test_folds(cfg):
    df = load_training_table(cfg)
    st = make_folds(df, "stratified", 2, 0)
    assert set(st.fold) == {0, 1}
    lot = make_folds(df, "leave_one_type_out")
    for k, g in lot.groupby("fold"):
        assert g["doc_type"].nunique() == 1


def test_dataset_items(cfg):
    df = load_training_table(cfg)
    bank = TemplateBank(cfg["annotations"])
    ds = DocumentDataset(df, bank, tuple(cfg["input_size"]), AttackFactory(seed=0), p_attack=1.0, train=True)
    items = [ds[i] for i in range(10)]
    for it in items:
        assert it["image"].shape == (3, 96, 160)
        assert it["mask"].shape == (1, 96, 160)
    genuine_known = [it for it in items if df.iloc[int(it["index"])]["doc_type"] == "card" and it["attack"] != "none/none"]
    assert genuine_known, "expected synthetic attacks on genuine known-template cards"
    assert all(it["label"] == 1 and it["mask_known"] for it in genuine_known)
    unknown = [it for it in items if int(it["group"]) == -1]
    assert all(not it["valid"].any() for it in unknown)


@pytest.mark.parametrize("view", ["global", "forensic", "region", "diff"])
def test_view_forward_backward(cfg, view):
    df = load_training_table(cfg)
    ds = DocumentDataset(df, TemplateBank(cfg["annotations"]), tuple(cfg["input_size"]), AttackFactory(seed=0),
                         p_attack=0.5, train=True)
    batch = next(iter(DataLoader(ds, batch_size=5, shuffle=True)))
    model = build_view(view, cfg["views"][view], pretrained=False, img_size=cfg["input_size"])
    out = model(batch)
    assert out["logit"].shape == (5,)
    loss = compute_loss(out, batch, cfg["train"])
    loss.backward()
    assert torch.isfinite(loss)
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert any(g is not None and g.abs().sum() > 0 for g in grads)


def test_end_to_end(cfg, tmp_path, monkeypatch):
    runs = tmp_path / "runs"
    for view in ["global", "forensic", "region", "diff"]:
        for fold in (0, 1):
            best = run(cfg, view, fold, runs, pretrained=False, max_steps=2, device="cpu")
            assert np.isfinite(best["score"])
    oof = stack.load_oof(runs)
    assert len(oof) == 40 and {"global", "forensic", "region", "diff"} <= set(oof.columns)
    monkeypatch.setattr("sys.argv", ["stack", "--runs", str(runs)])
    stack.main()
    assert (runs / "fuser.json").exists() and (runs / "results.md").exists()
    # inference with the same (random-init) backbones
    import yaml

    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    monkeypatch.setattr("freuid.train.build_view",
                        lambda name, c, pretrained=None, img_size=None: build_view(name, c, False, img_size))
    out = tmp_path / "sub.csv"
    monkeypatch.setattr("sys.argv", ["infer", "--config", str(cfg_path), "--runs", str(runs), "--out", str(out),
                                     "--device", "cpu"])
    infer.main()
    sub = pd.read_csv(out)
    assert len(sub) == 6 and list(sub.columns) == ["id", "score"] and sub["score"].notna().all()
