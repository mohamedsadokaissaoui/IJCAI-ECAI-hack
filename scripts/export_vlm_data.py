"""Export supervised fine-tuning data for the VLM judge from the attack factory.

    python scripts/export_vlm_data.py --config configs/default.yaml --n 20000 --out runs/vlm_data
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from freuid.attacks import AttackFactory  # noqa: E402
from freuid.data import DocumentDataset, load_training_table  # noqa: E402
from freuid.templates import TemplateBank  # noqa: E402
from freuid.train import load_cfg  # noqa: E402
from freuid.vlm_judge import export_sft  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--out", default="runs/vlm_data")
    a = ap.parse_args()
    cfg = load_cfg(a.config)
    df = load_training_table(cfg)
    att = cfg["attacks"]
    ds = DocumentDataset(df, TemplateBank(cfg["annotations"]), tuple(cfg["input_size"]),
                         AttackFactory(att["families"], exclude=set(att.get("exclude") or [])),
                         p_attack=att["p_attack"], train=True)
    print(f"wrote {export_sft(ds, a.out, a.n)}")


if __name__ == "__main__":
    main()
