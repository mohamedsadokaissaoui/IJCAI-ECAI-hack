"""Attack factory: synthetic fraud placed on genuine training documents.

Every attack returns the forged image, a pixel mask of what changed and metadata
(family, generator, field). The mask supervises patch-level localisation and the
metadata becomes the target explanation for the VLM judge.

To keep the detector from learning one generator's fingerprint, each family has several
generators, and whole generators can be held out (``exclude``) for validation.
Extra generators (e.g. a diffusion inpainting model) can be plugged in with ``register``.
"""
from __future__ import annotations

import string
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .templates import Field

FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
]


@dataclass
class AttackResult:
    image: np.ndarray            # H,W,3 uint8 RGB
    mask: np.ndarray             # H,W uint8 {0,1}: pixels the attack changed
    meta: dict = field(default_factory=dict)


Generator = Callable[..., AttackResult]


def _clip_box(box, w, h):
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    return x1, y1, x2, y2


def _color_transfer(src: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Match LAB mean/std of ``src`` to ``ref`` (both RGB uint8)."""
    s = cv2.cvtColor(src, cv2.COLOR_RGB2LAB).astype(np.float32)
    r = cv2.cvtColor(ref, cv2.COLOR_RGB2LAB).astype(np.float32)
    s = (s - s.mean((0, 1))) / (s.std((0, 1)) + 1e-6) * r.std((0, 1)) + r.mean((0, 1))
    return cv2.cvtColor(np.clip(s, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)


# --------------------------------------------------------------------------- local attacks
def portrait_swap(img, fld: Field, rng, donor: np.ndarray, generator: str = "poisson") -> AttackResult:
    h, w = img.shape[:2]
    x1, y1, x2, y2 = _clip_box(fld.box, w, h)
    bw, bh = x2 - x1, y2 - y1
    patch = cv2.resize(donor, (bw, bh), interpolation=cv2.INTER_AREA)
    patch = _color_transfer(patch, img[y1:y2, x1:x2])
    out = img.copy()
    mask = np.zeros((h, w), np.uint8)
    if generator == "hard_paste":
        out[y1:y2, x1:x2] = patch
        mask[y1:y2, x1:x2] = 1
    elif generator == "feather":
        a = np.zeros((bh, bw), np.float32)
        m = max(2, min(bw, bh) // 12)
        a[m:-m, m:-m] = 1
        a = cv2.GaussianBlur(a, (0, 0), m / 2)[..., None]
        out[y1:y2, x1:x2] = (a * patch + (1 - a) * img[y1:y2, x1:x2]).astype(np.uint8)
        mask[y1:y2, x1:x2] = (a[..., 0] > 0.05)
    elif generator == "poisson":
        m = np.full((bh, bw), 255, np.uint8)
        m[:2], m[-2:], m[:, :2], m[:, -2:] = 0, 0, 0, 0
        center = (x1 + bw // 2, y1 + bh // 2)
        try:
            out = cv2.seamlessClone(patch, img, m, center, cv2.NORMAL_CLONE)
        except cv2.error:
            out[y1:y2, x1:x2] = patch
        mask[y1:y2, x1:x2] = 1
    else:
        raise ValueError(generator)
    return AttackResult(out, mask, {"family": "portrait_swap", "generator": generator, "field": fld.name})


def _sub_band(fld: Field, w, h, rng, min_frac=0.3, max_frac=0.8):
    """A random text-line-like band inside a text field."""
    x1, y1, x2, y2 = _clip_box(fld.box, w, h)
    bw, bh = x2 - x1, y2 - y1
    lines = int(rng.integers(1, 4))
    lh = max(6, bh // lines)
    yy = y1 + int(rng.integers(0, max(1, bh - lh + 1)))
    ww = max(8, int(bw * rng.uniform(min_frac, max_frac)))
    xx = x1 + int(rng.integers(0, max(1, bw - ww + 1)))
    return xx, yy, min(x2, xx + ww), min(y2, yy + lh)


def text_copy_move(img, fld: Field, rng, generator: str = "copy_move") -> AttackResult:
    h, w = img.shape[:2]
    x1, y1, x2, y2 = _sub_band(fld, w, h, rng)
    bh, bw = y2 - y1, x2 - x1
    cw = max(4, int(bh * rng.uniform(0.4, 0.8)))  # roughly one glyph
    out, mask = img.copy(), np.zeros((h, w), np.uint8)
    if bw < 2 * cw + 2:
        return AttackResult(out, mask, {"family": "text_edit", "generator": generator, "field": fld.name})
    a = x1 + int(rng.integers(0, bw - cw))
    b = x1 + int(rng.integers(0, bw - cw))
    if generator == "copy_move":
        out[y1:y2, b:b + cw] = img[y1:y2, a:a + cw]
        mask[y1:y2, b:b + cw] = 1
    elif generator == "swap":
        out[y1:y2, b:b + cw] = img[y1:y2, a:a + cw]
        out[y1:y2, a:a + cw] = img[y1:y2, b:b + cw]
        mask[y1:y2, a:a + cw] = 1
        mask[y1:y2, b:b + cw] = 1
    else:
        raise ValueError(generator)
    return AttackResult(out, mask, {"family": "text_edit", "generator": generator, "field": fld.name})


def _random_text(rng, n):
    alphabet = string.ascii_uppercase + string.digits + " "
    return "".join(rng.choice(list(alphabet), size=n)).strip() or "A"


def erase_retype(img, fld: Field, rng, generator: str = "telea", fonts=None) -> AttackResult:
    h, w = img.shape[:2]
    x1, y1, x2, y2 = _sub_band(fld, w, h, rng)
    region = img[y1:y2, x1:x2]
    gray = cv2.cvtColor(region, cv2.COLOR_RGB2GRAY)
    ink = gray < np.percentile(gray, 25)
    ink_rgb = region[ink].mean(0) if ink.any() else np.array([20, 20, 20])
    hole = np.zeros((h, w), np.uint8)
    hole[y1:y2, x1:x2] = 255
    flag = cv2.INPAINT_TELEA if generator == "telea" else cv2.INPAINT_NS
    out = cv2.inpaint(img, hole, 3, flag)
    fonts = [f for f in (fonts or FONT_CANDIDATES) if Path(f).exists()]
    size = max(8, int((y2 - y1) * rng.uniform(0.6, 0.85)))
    font = ImageFont.truetype(str(rng.choice(fonts)), size) if fonts else ImageFont.load_default()
    text = _random_text(rng, int(rng.integers(3, 14)))
    pil = Image.fromarray(out)
    ImageDraw.Draw(pil).text((x1 + 2, y1), text, fill=tuple(int(c) for c in ink_rgb), font=font)
    out = np.asarray(pil).copy()
    mask = (hole > 0).astype(np.uint8)
    return AttackResult(out, mask, {"family": "erase_retype", "generator": generator, "field": fld.name})


# --------------------------------------------------------------------------- global attack
def print_capture(img, rng, generator: str = "moire") -> AttackResult:
    """Simulate printing / screen display and re-capture with a camera."""
    h, w = img.shape[:2]
    out = img.astype(np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    if generator == "moire":
        f, th = rng.uniform(0.15, 0.6), rng.uniform(0, np.pi)
        pattern = np.sin(f * (xx * np.cos(th) + yy * np.sin(th)))
        out *= (1 + rng.uniform(0.03, 0.09) * pattern)[..., None]
    elif generator == "halftone":
        p = int(rng.integers(3, 6))
        dots = (np.sin(xx * np.pi / p) * np.sin(yy * np.pi / p) > 0).astype(np.float32)
        out = out * (0.92 + 0.08 * dots[..., None])
    elif generator == "screen":
        p = int(rng.integers(2, 4))
        sub = np.stack([(xx.astype(int) % (3 * p)) // p == c for c in range(3)], -1).astype(np.float32)
        out = out * (0.85 + 0.15 * sub)
    else:
        raise ValueError(generator)
    # glare
    cx, cy, r = rng.uniform(0, w), rng.uniform(0, h), rng.uniform(0.2, 0.5) * max(h, w)
    glare = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * r * r)))
    out = out + rng.uniform(0, 60) * glare[..., None]
    out = np.clip(out, 0, 255).astype(np.uint8)
    # perspective + blur
    d = rng.uniform(0.0, 0.04) * np.array([w, h])
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = src + rng.uniform(-1, 1, (4, 2)).astype(np.float32) * d
    M = cv2.getPerspectiveTransform(src, dst.astype(np.float32))
    out = cv2.warpPerspective(out, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
    out = cv2.GaussianBlur(out, (0, 0), rng.uniform(0.3, 1.2))
    out = jpeg(out, int(rng.integers(55, 90)))
    return AttackResult(out, np.ones((h, w), np.uint8), {"family": "print_capture", "generator": generator, "field": "whole_document"})


def jpeg(img: np.ndarray, quality: int) -> np.ndarray:
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
    return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def common_augment(img: np.ndarray, rng, p: float = 0.5) -> np.ndarray:
    """Applied to genuine AND forged images alike, so 'processed' never means 'fake'."""
    if rng.random() < p:
        img = jpeg(img, int(rng.integers(60, 98)))
    if rng.random() < p * 0.5:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.2, 0.8))
    if rng.random() < p * 0.5:
        g = rng.uniform(0.8, 1.2)
        img = np.clip(255 * (img / 255.0) ** g, 0, 255).astype(np.uint8)
    return img


# --------------------------------------------------------------------------- factory
DEFAULT_GENERATORS: dict[str, list[str]] = {
    "portrait_swap": ["hard_paste", "feather", "poisson"],
    "text_edit": ["copy_move", "swap"],
    "erase_retype": ["telea", "ns"],
    "print_capture": ["moire", "halftone", "screen"],
}


class AttackFactory:
    def __init__(self, families: dict[str, float] | None = None, exclude: set[str] | None = None,
                 only: set[str] | None = None, seed: int | None = None):
        self.families = families or {"portrait_swap": 0.3, "text_edit": 0.25, "erase_retype": 0.25, "print_capture": 0.2}
        self.generators = {k: list(v) for k, v in DEFAULT_GENERATORS.items()}
        self.custom: dict[str, Generator] = {}
        self.exclude, self.only = set(exclude or ()), set(only) if only else None
        self.rng = np.random.default_rng(seed)

    def register(self, family: str, name: str, fn: Generator):
        """Add a generator, e.g. ``register('erase_retype', 'sd_inpaint', fn)`` with
        ``fn(img, field, rng) -> AttackResult``."""
        self.generators.setdefault(family, []).append(name)
        self.custom[f"{family}/{name}"] = fn

    def _allowed(self, family):
        names = [g for g in self.generators.get(family, []) if f"{family}/{g}" not in self.exclude]
        if self.only is not None:
            names = [g for g in names if f"{family}/{g}" in self.only]
        return names

    def __call__(self, img: np.ndarray, fields: list[Field], donor_face: np.ndarray | None = None) -> AttackResult:
        rng = self.rng
        faces = [f for f in fields if f.kind == "face"]
        texts = [f for f in fields if f.kind == "text"]
        fams = [f for f, p in self.families.items() if p > 0 and self._allowed(f)]
        fams = [f for f in fams if not (f == "portrait_swap" and (not faces or donor_face is None))]
        fams = [f for f in fams if not (f in ("text_edit", "erase_retype") and not texts)]
        if not fams:
            raise RuntimeError("no attack family applicable to this image")
        p = np.array([self.families[f] for f in fams], dtype=float)
        fam = str(rng.choice(fams, p=p / p.sum()))
        gen = str(rng.choice(self._allowed(fam)))
        key = f"{fam}/{gen}"
        if key in self.custom:
            pool = faces if fam == "portrait_swap" else texts
            return self.custom[key](img, pool[int(rng.integers(len(pool)))] if pool else None, rng)
        if fam == "portrait_swap":
            return portrait_swap(img, faces[int(rng.integers(len(faces)))], rng, donor_face, gen)
        if fam == "text_edit":
            return text_copy_move(img, texts[int(rng.integers(len(texts)))], rng, gen)
        if fam == "erase_retype":
            return erase_retype(img, texts[int(rng.integers(len(texts)))], rng, gen)
        return print_capture(img, rng, gen)
