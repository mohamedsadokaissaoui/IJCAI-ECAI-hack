"""Shared heads and backbone helpers."""
from __future__ import annotations

import timm
import torch
import torch.nn.functional as F
from torch import nn


class PatchMILHead(nn.Module):
    """Multiple-instance head: every patch gets a fraud logit; the document logit pools them.

    Pooling mixes attention-weighted mean (finds the suspicious region) and top-k mean
    (one forged field is enough to make a document fraudulent).
    """

    def __init__(self, dim: int, hidden: int = 256, topk_frac: float = 0.05):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.patch = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, 1))
        self.attn = nn.Sequential(nn.Linear(dim, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        self.mix = nn.Parameter(torch.tensor(0.0))
        self.topk_frac = topk_frac

    def forward(self, tokens: torch.Tensor):
        t = self.norm(tokens)
        pl = self.patch(t).squeeze(-1)                       # B,N
        a = torch.softmax(self.attn(t).squeeze(-1), dim=1)  # B,N
        att = (a * pl).sum(1)
        k = max(1, int(round(self.topk_frac * pl.shape[1])))
        top = pl.topk(k, dim=1).values.mean(1)
        m = torch.sigmoid(self.mix)
        return m * att + (1 - m) * top, pl


def to_tokens(feats: torch.Tensor, prefix: int = 0):
    """Backbone features -> (tokens B,N,D, grid (h, w) or None)."""
    if feats.dim() == 4:  # CNN: B,C,h,w
        b, c, h, w = feats.shape
        return feats.flatten(2).transpose(1, 2), (h, w)
    return feats[:, prefix:], None


def patch_targets(mask: torch.Tensor, grid: tuple[int, int]) -> torch.Tensor:
    """Attack mask (B,1,H,W) -> fraction-of-patch-attacked > 0.25 as (B,N) targets."""
    frac = F.adaptive_avg_pool2d(mask, grid)
    return (frac.flatten(1) > 0.25).float()


def create_backbone(name: str, pretrained: bool, in_chans: int = 3, img_size=None, **kw):
    kwargs = dict(pretrained=pretrained, num_classes=0, in_chans=in_chans, **kw)
    if img_size is not None and any(s in name for s in ("vit", "eva", "deit", "dinov2", "siglip")):
        kwargs.update(img_size=tuple(img_size), dynamic_img_size=True, dynamic_img_pad=True)
    return timm.create_model(name, **kwargs)


def vit_grid(model, H: int, W: int):
    p = model.patch_embed.patch_size
    p = p if isinstance(p, (tuple, list)) else (p, p)
    return (-(-H // p[0]), -(-W // p[1]))
