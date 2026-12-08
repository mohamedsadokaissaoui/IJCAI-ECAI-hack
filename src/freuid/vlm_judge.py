"""Stage 2: a small vision-language model that re-checks uncertain documents and explains its verdict.

Training targets come for free from the attack factory: every synthetic forgery knows
its family, generator and field, so its explanation is written from that metadata.
Genuine documents get a "no inconsistency found" target. No manual labelling.

The judge needs ``transformers`` (and ``peft`` for a LoRA adapter); they are imported
lazily so the rest of the pipeline runs without them.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

PROMPT = (
    "You are a forensic examiner of identity documents. Look at the document and the "
    "highlighted regions. Answer with JSON only: "
    '{"verdict": "genuine" | "forged", "confidence": 0-1, "region": "<field or none>", "evidence": "<one sentence>"}'
)

EVIDENCE = {
    "portrait_swap": "The {field} looks pasted in: its edges, lighting and print texture do not match the card around it.",
    "text_edit": "Characters in the {field} field are duplicated or shifted, with spacing that breaks the line rhythm.",
    "erase_retype": "The {field} field was erased and retyped: smoothed background and a font that differs from the template.",
    "print_capture": "The whole document was re-captured from a print or screen: moire or halftone patterns, glare and perspective.",
}
GENUINE = "Portrait, text fields and print texture are consistent with the document template."


def target_for(meta: dict, label: int) -> dict:
    fam = meta.get("family", "none")
    if label == 0 or fam == "none":
        return {"verdict": "genuine", "confidence": 0.9, "region": "none", "evidence": GENUINE}
    field = meta.get("field", "document").replace("_", " ")
    return {"verdict": "forged", "confidence": 0.9, "region": meta.get("field", "document"),
            "evidence": EVIDENCE.get(fam, "Local inconsistencies with the document template.").format(field=field)}


def export_sft(dataset, out_dir: str | Path, n: int, seed: int = 0) -> Path:
    """Write ``n`` training examples (images + chat JSONL) from a training DocumentDataset."""
    import cv2

    out_dir = Path(out_dir)
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    path = out_dir / "train.jsonl"
    with path.open("w") as fh:
        for k in range(n):
            i = int(rng.integers(len(dataset)))
            item = dataset[i]
            img = (item["image"].numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
            fam, gen = item["attack"].split("/")
            row = dataset.df.iloc[i]
            meta = {"family": fam, "generator": gen, "field": item["attack_field"]}
            label = int(item["label"])
            f = out_dir / "images" / f"{k:06d}.jpg"
            cv2.imwrite(str(f), cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
            fh.write(json.dumps({
                "messages": [
                    {"role": "user", "content": [{"type": "image", "image": str(f)}, {"type": "text", "text": PROMPT}]},
                    {"role": "assistant", "content": [{"type": "text", "text": json.dumps(target_for(meta, label))}]},
                ],
                "source_id": str(row["id"]),
            }) + "\n")
    return path


def parse(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    try:
        d = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        d = {}
    verdict = str(d.get("verdict", "genuine")).lower()
    conf = float(d.get("confidence", 0.5)) if isinstance(d.get("confidence", 0.5), (int, float)) else 0.5
    p_forged = conf if verdict == "forged" else 1 - conf
    return {"p_forged": float(np.clip(p_forged, 0, 1)), "region": d.get("region", "none"),
            "evidence": d.get("evidence", ""), "raw": text}


class VLMJudge:
    def __init__(self, model_id: str, adapter: str | None = None, device: str = "cuda", max_new_tokens: int = 96):
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForImageTextToText.from_pretrained(model_id, torch_dtype="auto").to(device).eval()
        if adapter and Path(adapter).exists():
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, adapter).eval()
        self.device, self.max_new_tokens = device, max_new_tokens

    def __call__(self, image_rgb: np.ndarray) -> dict:
        import torch
        from PIL import Image

        msgs = [{"role": "user", "content": [{"type": "image", "image": Image.fromarray(image_rgb)},
                                              {"type": "text", "text": PROMPT}]}]
        inputs = self.processor.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True,
                                                    return_dict=True, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        text = self.processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        return parse(text)
