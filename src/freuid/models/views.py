"""The four views of a document. Each returns {"logit": (B,), "patch_logits": (B,N), "grid": (h,w)}."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from ..data import normalise
from ..forensic import ForensicStem
from ..lora import inject_lora
from .heads import PatchMILHead, create_backbone, to_tokens, vit_grid


class GlobalView(nn.Module):
    """A. Frozen ViT (DINOv2 by default) + LoRA on attention + patch MIL head."""

    def __init__(self, backbone="vit_large_patch14_reg4_dinov2.lvd142m", pretrained=True, img_size=(448, 728),
                 lora_rank=16, lora_alpha=32, lora_targets=("qkv",)):
        super().__init__()
        self.backbone = create_backbone(backbone, pretrained, img_size=img_size)
        self.n_lora = inject_lora(self.backbone, tuple(lora_targets), lora_rank, lora_alpha)
        self.prefix = getattr(self.backbone, "num_prefix_tokens", 0)
        self.head = PatchMILHead(self.backbone.num_features)

    def forward(self, batch):
        x = batch["image"]
        feats = self.backbone.forward_features(normalise(x))
        tokens, grid = to_tokens(feats, self.prefix)
        if grid is None:
            grid = vit_grid(self.backbone, *x.shape[-2:])
        logit, pl = self.head(tokens)
        return {"logit": logit, "patch_logits": pl, "grid": grid}


class ForensicView(nn.Module):
    """B. SRM noise residuals + DCT energy -> CNN -> patch MIL head."""

    def __init__(self, backbone="efficientnet_b0", pretrained=True):
        super().__init__()
        self.stem = ForensicStem()
        self.backbone = create_backbone(backbone, pretrained, in_chans=ForensicStem.out_channels)
        self.head = PatchMILHead(self.backbone.num_features)

    def forward(self, batch):
        feats = self.backbone.forward_features(self.stem(batch["image"]))
        tokens, grid = to_tokens(feats)
        logit, pl = self.head(tokens)
        return {"logit": logit, "patch_logits": pl, "grid": grid}


def crop_regions(images, boxes, valid, size, fallback_grid=(2, 3)):
    """Crop each valid field box to ``size``; documents without known fields get a tile grid."""
    crops, owners, kinds_out, flags = [], [], [], []
    B, _, H, W = images.shape
    for b in range(B):
        bx = boxes[b][valid[b]]
        if bx.numel() == 0:
            gh, gw = fallback_grid
            bx = torch.tensor([[W * j / gw, H * i / gh, W * (j + 1) / gw, H * (i + 1) / gh]
                               for i in range(gh) for j in range(gw)], device=images.device)
            fl = torch.zeros(len(bx), dtype=torch.bool)
        else:
            fl = torch.ones(len(bx), dtype=torch.bool)
        for k, (x1, y1, x2, y2) in enumerate(bx.round().long().tolist()):
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(W, max(x2, x1 + 2)), min(H, max(y2, y1 + 2))
            crops.append(F.interpolate(images[b:b + 1, :, y1:y2, x1:x2], size=size, mode="bilinear",
                                       align_corners=False))
            owners.append(b)
            flags.append(bool(fl[k]))
    return torch.cat(crops), torch.tensor(owners, device=images.device), torch.tensor(flags, device=images.device)


class RegionExperts(nn.Module):
    """C. Zoomed crops of face / text fields at high resolution, one shared expert with a kind embedding."""

    def __init__(self, backbone="convnext_nano", pretrained=True, crop=(224, 224), n_kinds=3):
        super().__init__()
        self.backbone = create_backbone(backbone, pretrained)
        d = self.backbone.num_features
        self.kind = nn.Embedding(n_kinds, d)  # face, text, tile (unknown template)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 256), nn.GELU(), nn.Linear(256, 1))
        self.crop = tuple(crop)

    def forward(self, batch):
        x = batch["image"]
        crops, owners, known = crop_regions(x, batch["boxes"], batch["valid"], self.crop)
        kinds = []
        for b in range(x.shape[0]):
            v = batch["valid"][b]
            kinds.append(batch["kinds"][b][v] if v.any() else torch.full((6,), 2, device=x.device))
        kinds = torch.cat(kinds)
        f = self.backbone(normalise(crops)) + self.kind(kinds)
        rl = self.head(f).squeeze(-1)
        B = x.shape[0]
        logit = torch.stack([torch.logsumexp(rl[owners == b], 0) - torch.log(torch.tensor(float((owners == b).sum())))
                             for b in range(B)])
        n = max(int((owners == b).sum()) for b in range(B))
        pl = torch.full((B, n), -10.0, device=x.device)
        for b in range(B):
            r = rl[owners == b]
            pl[b, :len(r)] = r
        out = {"logit": logit, "patch_logits": pl, "grid": None}
        if "mask" in batch:  # which crops contain attacked pixels -> region-level targets
            mcrops, _, _ = crop_regions(batch["mask"], batch["boxes"], batch["valid"], self.crop)
            frac = mcrops.flatten(1).mean(1)
            tgt = torch.zeros_like(pl)
            for b in range(B):
                r = frac[owners == b]
                tgt[b, :len(r)] = (r > 0.1).float()
            out["patch_targets"] = tgt
            out["patch_valid"] = pl > -10.0
        return out


class TemplateDiff(nn.Module):
    """D. Compare the document with the mean genuine document of its type.

    Input = [image, |image - template|]. For unknown types the template is replaced by a
    heavy local blur of the image itself, so the view degrades to a local-anomaly detector.
    """

    def __init__(self, backbone="resnet34", pretrained=True, templates: torch.Tensor | None = None):
        super().__init__()
        self.backbone = create_backbone(backbone, pretrained, in_chans=6)
        self.head = PatchMILHead(self.backbone.num_features)
        self.register_buffer("templates", templates if templates is not None else torch.zeros(0, 3, 1, 1),
                             persistent=False)

    def set_templates(self, t: torch.Tensor):
        self.templates = t.to(self.templates.device)

    def reference(self, x, group):
        ref = torch.empty_like(x)
        for b in range(x.shape[0]):
            g = int(group[b])
            if 0 <= g < self.templates.shape[0] and self.templates.shape[-1] > 1:
                ref[b] = F.interpolate(self.templates[g:g + 1], size=x.shape[-2:], mode="bilinear",
                                       align_corners=False)[0]
            else:
                k = 15
                pooled = F.avg_pool2d(x[b:b + 1], k, stride=1, padding=k // 2, count_include_pad=False)
                ref[b] = pooled[0]
        return ref

    def forward(self, batch):
        x = batch["image"]
        ref = self.reference(x, batch["group"])
        inp = torch.cat([normalise(x), (x - ref).abs() * 4.0], 1)
        tokens, grid = to_tokens(self.backbone.forward_features(inp))
        logit, pl = self.head(tokens)
        return {"logit": logit, "patch_logits": pl, "grid": grid}


VIEWS = {"global": GlobalView, "forensic": ForensicView, "region": RegionExperts, "diff": TemplateDiff}


def build_view(name: str, cfg: dict, pretrained: bool | None = None, img_size=None) -> nn.Module:
    kw = dict(cfg)
    if pretrained is not None:
        kw["pretrained"] = pretrained
    if name == "global" and img_size is not None:
        kw.setdefault("img_size", img_size)
    return VIEWS[name](**kw)
