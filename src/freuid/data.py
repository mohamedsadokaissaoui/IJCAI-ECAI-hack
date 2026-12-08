"""Data loading, folds and the training dataset."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import Dataset

from .attacks import AttackFactory, common_augment
from .templates import Field, TemplateBank

MAX_FIELDS = 8
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


# --------------------------------------------------------------------------- tables
def read_table(csv: str | Path, image_dir: str | Path, id_col: str, label_col: str | None,
               type_col: str | None, source: str, ext: str = "") -> pd.DataFrame:
    """Normalise any label file to columns: id, path, label, doc_type, source."""
    df = pd.read_csv(csv)
    out = pd.DataFrame({"id": df[id_col].astype(str)})
    out["path"] = [str(Path(image_dir) / (i if Path(i).suffix else i + ext)) for i in out["id"]]
    out["label"] = df[label_col].astype(int) if label_col and label_col in df else -1
    out["doc_type"] = df[type_col].astype(str) if type_col and type_col in df else "unknown"
    out["source"] = source
    return out


def load_training_table(cfg: dict) -> pd.DataFrame:
    d = cfg["data"]
    tables = [read_table(d["labels_csv"], d["image_dir"], d["id_col"], d["label_col"], d.get("type_col"),
                         "freuid", d.get("ext", ""))]
    for extra in d.get("extra", []) or []:  # e.g. IDNet: same five columns after indexing
        tables.append(read_table(extra["csv"], extra["image_dir"], extra.get("id_col", "id"),
                                 extra.get("label_col", "label"), extra.get("type_col", "doc_type"),
                                 extra.get("source", "extra"), extra.get("ext", "")))
    return pd.concat(tables, ignore_index=True)


def make_folds(df: pd.DataFrame, scheme: str = "stratified", n_folds: int = 5, seed: int = 42) -> pd.DataFrame:
    """``stratified``: label x doc_type strata. ``leave_one_type_out``: fold k holds out doc type k
    (the test that matters: does the model work on document types it never saw?)."""
    df = df.copy()
    if scheme == "leave_one_type_out":
        types = sorted(df["doc_type"].unique())
        df["fold"] = df["doc_type"].map({t: i for i, t in enumerate(types)})
    elif scheme == "stratified":
        strata = df["label"].astype(str) + "|" + df["doc_type"].astype(str)
        df["fold"] = -1
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        for k, (_, va) in enumerate(skf.split(df, strata)):
            df.loc[df.index[va], "fold"] = k
    else:
        raise ValueError(scheme)
    return df


# --------------------------------------------------------------------------- geometry
def letterbox(img: np.ndarray, size: tuple[int, int], fill: int = 0):
    """Resize keeping aspect ratio into (H, W); returns image, scale, (pad_x, pad_y)."""
    H, W = size
    h, w = img.shape[:2]
    s = min(H / h, W / w)
    nh, nw = max(1, round(h * s)), max(1, round(w * s))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    out = np.full((H, W, 3), fill, np.uint8)
    px, py = (W - nw) // 2, (H - nh) // 2
    out[py:py + nh, px:px + nw] = resized
    return out, s, (px, py)


def to_tensor(img: np.ndarray) -> torch.Tensor:
    x = img.astype(np.float32) / 255.0
    return torch.from_numpy(x.transpose(2, 0, 1).copy())


def normalise(x: torch.Tensor) -> torch.Tensor:
    m = torch.tensor(MEAN, device=x.device)[:, None, None]
    s = torch.tensor(STD, device=x.device)[:, None, None]
    return (x - m) / s if x.dim() == 3 else (x - m[None]) / s[None]


def read_rgb(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def fields_to_tensors(fields: list[Field]):
    boxes = torch.zeros(MAX_FIELDS, 4)
    kinds = torch.zeros(MAX_FIELDS, dtype=torch.long)
    valid = torch.zeros(MAX_FIELDS, dtype=torch.bool)
    for i, f in enumerate(fields[:MAX_FIELDS]):
        boxes[i] = torch.tensor(f.box)
        kinds[i] = f.kind_id
        valid[i] = True
    return boxes, kinds, valid


# --------------------------------------------------------------------------- dataset
class DocumentDataset(Dataset):
    """Yields dicts with everything every view needs.

    image (3,H,W) in [0,1]; label; fields in input coordinates (boxes, kinds, valid);
    mask (1,H,W) of attacked pixels; mask_known (bool); group (template id, -1 if unknown).
    During training, genuine images are turned into synthetic attacks with probability
    ``p_attack`` (labels of synthetic images are 1 by construction).
    """

    def __init__(self, df: pd.DataFrame, templates: TemplateBank, size: tuple[int, int],
                 factory: AttackFactory | None = None, p_attack: float = 0.0, train: bool = False,
                 seed: int = 0):
        self.df = df.reset_index(drop=True)
        self.templates, self.size = templates, tuple(size)
        self.factory, self.p_attack, self.train = factory, p_attack, train
        self.rng = np.random.default_rng(seed)
        self._donors = self.df.index[self.df["label"] == 0].tolist()

    def __len__(self):
        return len(self.df)

    def _donor_face(self):
        for _ in range(5):
            j = self._donors[int(self.rng.integers(len(self._donors)))] if self._donors else None
            if j is None:
                return None
            img = read_rgb(self.df.at[j, "path"])
            _, fields = self.templates.fields_for_image(img.shape[1], img.shape[0])
            faces = [f for f in fields if f.name == "portrait"] or [f for f in fields if f.kind == "face"]
            if faces:
                x1, y1, x2, y2 = (int(v) for v in faces[0].box)
                return img[y1:y2, x1:x2]
        return None

    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = read_rgb(row["path"])
        h, w = img.shape[:2]
        group, fields = self.templates.fields_for_image(w, h)
        label = int(row["label"])
        mask = np.zeros((h, w), np.uint8)
        mask_known = label == 0  # genuine: we know nothing was changed
        meta = {"family": "none", "generator": "none", "field": "none"}
        if self.train and self.factory is not None and label == 0 and self.rng.random() < self.p_attack:
            try:
                res = self.factory(img, fields, donor_face=self._donor_face())
                img, mask, meta = res.image, res.mask, res.meta
                label, mask_known = 1, True
            except RuntimeError:
                pass
        if self.train:
            img = common_augment(img, self.rng)
        lb, s, (px, py) = letterbox(img, self.size)
        lmask, _, _ = letterbox(np.repeat(mask[..., None], 3, -1), self.size)
        fields = [f.scaled(s, s, px, py) for f in fields]
        boxes, kinds, valid = fields_to_tensors(fields)
        return {
            "image": to_tensor(lb),
            "label": torch.tensor(label, dtype=torch.float32),
            "mask": torch.from_numpy(lmask[..., :1].transpose(2, 0, 1).astype(np.float32)),
            "mask_known": torch.tensor(mask_known),
            "boxes": boxes, "kinds": kinds, "valid": valid,
            "group": torch.tensor(self.templates.index(group)),
            "index": torch.tensor(i),
            "attack": f"{meta['family']}/{meta['generator']}",
            "attack_field": meta["field"],
        }
