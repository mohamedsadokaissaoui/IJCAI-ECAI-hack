"""LoRA fine-tuning of the VLM judge on data from scripts/export_vlm_data.py.

Plain transformers + peft loop (no trainer framework), loss on the assistant answer only.
Needs a GPU and `pip install -r requirements-vlm.txt`.

    python scripts/train_vlm_judge.py --data runs/vlm_data/train.jsonl --out runs/vlm_judge
"""
import argparse
import json
import random
from pathlib import Path

import torch
from PIL import Image


def load_rows(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def with_images(messages):
    out = []
    for m in messages:
        content = []
        for c in m["content"]:
            content.append({"type": "image", "image": Image.open(c["image"]).convert("RGB")} if c["type"] == "image" else c)
        out.append({"role": m["role"], "content": content})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-VL-4B-Instruct")
    ap.add_argument("--out", default="runs/vlm_judge")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=8)
    a = ap.parse_args()

    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoProcessor

    proc = AutoProcessor.from_pretrained(a.model)
    model = AutoModelForImageTextToText.from_pretrained(a.model, torch_dtype=torch.bfloat16).cuda()
    model.gradient_checkpointing_enable()
    model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05,
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
    model.print_trainable_parameters()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr)
    rows = load_rows(a.data)
    model.train()
    step = 0
    for epoch in range(a.epochs):
        random.shuffle(rows)
        for i, row in enumerate(rows):
            msgs = with_images(row["messages"])
            full = proc.apply_chat_template(msgs, tokenize=True, return_dict=True, return_tensors="pt")
            prompt = proc.apply_chat_template(msgs[:1], add_generation_prompt=True, tokenize=True,
                                              return_dict=True, return_tensors="pt")
            labels = full["input_ids"].clone()
            labels[:, : prompt["input_ids"].shape[1]] = -100
            batch = {k: v.cuda() for k, v in full.items()}
            loss = model(**batch, labels=labels.cuda()).loss / a.grad_accum
            loss.backward()
            if (i + 1) % a.grad_accum == 0:
                opt.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step % 20 == 0:
                    print(f"epoch {epoch} step {step} loss {loss.item() * a.grad_accum:.4f}")
    model.save_pretrained(a.out)
    proc.save_pretrained(a.out)
    print(f"saved adapter to {a.out}")


if __name__ == "__main__":
    main()
