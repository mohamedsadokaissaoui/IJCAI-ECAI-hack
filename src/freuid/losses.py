"""Losses: focal BCE, a low-FPR ranking loss aligned with APCER@1%BPCER, and patch localisation."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def focal_bce(logits: torch.Tensor, target: torch.Tensor, gamma: float = 2.0, alpha: float = 0.5) -> torch.Tensor:
    target = target.float()
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    p = torch.sigmoid(logits)
    pt = target * p + (1 - target) * (1 - p)
    w = target * alpha + (1 - target) * (1 - alpha)
    return (2 * w * (1 - pt).pow(gamma) * bce).mean()


def low_fpr_ranking(logits: torch.Tensor, target: torch.Tensor, max_fpr: float = 0.01,
                    margin: float = 1.0, min_neg: int = 1) -> torch.Tensor:
    """Push every attack above the hardest bona fide documents.

    Only the top ``max_fpr`` fraction of negatives (at least ``min_neg``) is used, which is
    the region that decides APCER at a 1% BPCER operating point (partial-AUC surrogate).
    """
    pos, neg = logits[target > 0.5], logits[target <= 0.5]
    if pos.numel() == 0 or neg.numel() == 0:
        return logits.sum() * 0.0
    k = max(min_neg, int(round(max_fpr * neg.numel())))
    hard = neg.topk(min(k, neg.numel())).values
    return F.softplus(margin - (pos[:, None] - hard[None, :])).mean()


def patch_localisation(patch_logits: torch.Tensor, patch_target: torch.Tensor,
                       valid: torch.Tensor) -> torch.Tensor:
    """BCE on patch logits where the attack mask is known (synthetic attacks and bona fide images).

    patch_logits, patch_target: (B, N); valid: (B,) bool. Real attacks of unknown location are skipped.
    """
    if valid.sum() == 0:
        return patch_logits.sum() * 0.0
    return F.binary_cross_entropy_with_logits(patch_logits[valid], patch_target[valid].float())
