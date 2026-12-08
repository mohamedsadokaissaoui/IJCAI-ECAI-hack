"""Fixed forensic filters: SRM noise residuals and blockwise DCT high-frequency energy.

They expose traces that RGB backbones tend to ignore: resampling and splicing noise,
inconsistent JPEG grids from local digital edits, and halftone / moire patterns from
print-and-capture attacks.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

_SRM = [
    # 1st-order edge residual
    [[0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 1, -2, 1, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]],
    # 2nd-order "square 3x3"
    [[0, 0, 0, 0, 0], [0, -1, 2, -1, 0], [0, 2, -4, 2, 0], [0, -1, 2, -1, 0], [0, 0, 0, 0, 0]],
    # "square 5x5"
    [[-1, 2, -2, 2, -1], [2, -6, 8, -6, 2], [-2, 8, -12, 8, -2], [2, -6, 8, -6, 2], [-1, 2, -2, 2, -1]],
]
_SRM_NORM = (2.0, 4.0, 12.0)


def _dct_matrix(n: int = 8) -> torch.Tensor:
    m = torch.zeros(n, n)
    for k in range(n):
        for i in range(n):
            m[k, i] = math.cos(math.pi * (2 * i + 1) * k / (2 * n)) * (math.sqrt(1 / n) if k == 0 else math.sqrt(2 / n))
    return m


class ForensicStem(nn.Module):
    """RGB in [0,1] (B,3,H,W) -> (B,5,H,W): 3 SRM residuals, DCT high-freq energy, luminance."""

    out_channels = 5

    def __init__(self, block: int = 8, clip: float = 3.0):
        super().__init__()
        k = torch.tensor(_SRM, dtype=torch.float32) / torch.tensor(_SRM_NORM)[:, None, None]
        self.register_buffer("srm", k[:, None])  # (3,1,5,5)
        self.register_buffer("dct", _dct_matrix(block))
        hf = torch.ones(block, block)
        hf[:3, :3] = 0  # drop low frequencies
        self.register_buffer("hf", hf)
        self.block, self.clip = block, clip

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])
        res = F.conv2d(y * 255.0, self.srm, padding=2).clamp(-self.clip, self.clip) / self.clip
        b = self.block
        H, W = y.shape[-2:]
        ph, pw = (-H) % b, (-W) % b
        yp = F.pad(y, (0, pw, 0, ph), mode="replicate") * 255.0
        blocks = yp.unfold(2, b, b).unfold(3, b, b)  # B,1,h,w,b,b
        coef = self.dct @ blocks @ self.dct.t()
        energy = (coef.abs() * self.hf).sum((-1, -2)) / self.hf.sum()
        energy = torch.log1p(energy)
        energy = F.interpolate(energy, size=(H + ph, W + pw), mode="nearest")[..., :H, :W]
        energy = energy / (energy.amax(dim=(-1, -2), keepdim=True) + 1e-6)
        return torch.cat([res, energy, y], dim=1)
