"""Draw each group's field boxes on a blank card (no dataset image is reproduced).

    python scripts/render_annotations.py --group MAURITIUS/ID --out assets/type_fields_mauritius.png
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

COLORS = {"face": (80, 190, 120), "text": (40, 170, 200)}  # RGB


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="annotations/type_fields.json")
    ap.add_argument("--group", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--width", type=int, default=1200)
    a = ap.parse_args()
    g = json.loads(Path(a.json).read_text())["groups"][a.group]
    tw, th = g["size"]
    s = a.width / tw
    W, H = a.width, int(th * s)
    pad = 24
    img = np.full((H + 2 * pad + 40, W + 2 * pad, 3), 255, np.uint8)
    cv2.rectangle(img, (pad, pad), (pad + W, pad + H), (245, 236, 226), -1)
    cv2.rectangle(img, (pad, pad), (pad + W, pad + H), (120, 120, 120), 2)
    for f in g["fields"]:
        x1, y1, x2, y2 = (int(v * s) for v in f["box"])
        c = COLORS[f["kind"]]
        cv2.rectangle(img, (pad + x1, pad + y1), (pad + x2, pad + y2), c, 3)
        cv2.putText(img, f"{f['name']} ({f['kind']})", (pad + x1 + 6, pad + y1 + 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (40, 40, 40), 1, cv2.LINE_AA)
    cv2.putText(img, f"{a.group}  template {tw}x{th}px  ·  {len(g['fields'])} fields",
                (pad, H + 2 * pad + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (60, 60, 60), 1, cv2.LINE_AA)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(a.out, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
