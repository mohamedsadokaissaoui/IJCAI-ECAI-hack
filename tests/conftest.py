"""Synthetic documents so the whole pipeline can run on CPU without the competition data."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

CARD = (300, 190)       # w, h of the known test template
UNKNOWN = (240, 160)    # a document type with no template
FIELDS = [
    {"name": "portrait", "kind": "face", "box": [15, 40, 95, 150]},
    {"name": "name", "kind": "text", "box": [110, 40, 285, 70]},
    {"name": "dob", "kind": "text", "box": [110, 85, 285, 115]},
    {"name": "number", "kind": "text", "box": [15, 160, 200, 182]},
]


def fake_card(rng, size=CARD, forged=False):
    w, h = size
    img = np.full((h, w, 3), (236, 226, 214), np.uint8)
    yy, xx = np.mgrid[0:h, 0:w]
    img = (img + 8 * np.sin(xx / 3.0)[..., None]).clip(0, 255).astype(np.uint8)  # guilloche-ish texture
    cv2.ellipse(img, (55, 95), (30, 40), 0, 0, 360, tuple(int(c) for c in rng.integers(60, 140, 3)), -1)
    for y in (60, 105, 177):
        cv2.putText(img, "".join(rng.choice(list("ABCDEFGH0123456789"), 8)), (115 if y < 170 else 18, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (30, 30, 40), 1, cv2.LINE_AA)
    if forged:
        x, y = int(rng.integers(110, 200)), int(rng.integers(40, 100))
        img[y:y + 20, x:x + 40] = rng.integers(0, 255, 3)
    return img


@pytest.fixture(scope="session")
def dataset(tmp_path_factory):
    root = tmp_path_factory.mktemp("freuid")
    (root / "train").mkdir()
    (root / "test").mkdir()
    rng = np.random.default_rng(0)
    rows = []
    for i in range(40):
        size = UNKNOWN if i % 5 == 4 else CARD
        forged = i % 3 == 0
        name = f"doc{i:03d}.png"
        cv2.imwrite(str(root / "train" / name), cv2.cvtColor(fake_card(rng, size, forged), cv2.COLOR_RGB2BGR))
        rows.append(f"{name},{int(forged)},{'card' if size == CARD else 'other'}")
    (root / "train_labels.csv").write_text("id,label,doc_type\n" + "\n".join(rows) + "\n")
    for i in range(6):
        cv2.imwrite(str(root / "test" / f"t{i}.png"), cv2.cvtColor(fake_card(rng, CARD, i % 2 == 0), cv2.COLOR_RGB2BGR))
    ann = root / "type_fields.json"
    ann.write_text(json.dumps({"groups": {"TEST/CARD": {"size": list(CARD), "fields": FIELDS}}}))
    return root


@pytest.fixture()
def cfg(dataset, tmp_path):
    return {
        "data": {"labels_csv": str(dataset / "train_labels.csv"), "image_dir": str(dataset / "train"),
                 "test_dir": str(dataset / "test"), "id_col": "id", "label_col": "label", "type_col": "doc_type",
                 "ext": "", "extra": []},
        "submission": {"id_col": "id", "score_col": "score"},
        "annotations": str(dataset / "type_fields.json"),
        "templates_npz": str(tmp_path / "templates.npz"),
        "input_size": [96, 160],
        "cv": {"scheme": "stratified", "n_folds": 2, "seed": 42},
        "attacks": {"p_attack": 0.5, "families": {"portrait_swap": 0.3, "text_edit": 0.25, "erase_retype": 0.25,
                                                   "print_capture": 0.2}, "exclude": []},
        "views": {
            "global": {"backbone": "vit_tiny_patch16_224", "lora_rank": 4, "lora_alpha": 8},
            "forensic": {"backbone": "resnet18"},
            "region": {"backbone": "resnet18", "crop": [64, 64]},
            "diff": {"backbone": "resnet18"},
        },
        "train": {"epochs": 1, "batch_size": 4, "lr": 1e-3, "weight_decay": 0.0, "workers": 0, "amp": False,
                  "focal_gamma": 2.0, "w_rank": 0.5, "w_patch": 0.3, "max_fpr": 0.01},
        "infer": {"tta_scales": [0.9, 1.0], "batch_size": 4, "vlm": {"enabled": False, "band": [0.4, 0.6], "weight": 0.3}},
        "vlm": {"model_id": "none", "adapter": None},
    }
