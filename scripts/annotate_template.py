"""Record the field boxes of one document group from one representative genuine image.

Opens the image, asks you to drag a box for each field (ENTER to confirm, c to skip) and
adds the group to annotations/type_fields.json with the image's pixel size.

    python scripts/annotate_template.py --image path/to/genuine.jpg --group "EGYPT/DL" \
        --fields portrait:face name:text dob:text doc_number:text
"""
import argparse
import json
from pathlib import Path

import cv2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--group", required=True)
    ap.add_argument("--fields", nargs="+", required=True, help="name:kind, kind in {face,text}")
    ap.add_argument("--json", default="annotations/type_fields.json")
    ap.add_argument("--max-display", type=int, default=1400)
    a = ap.parse_args()

    img = cv2.imread(a.image)
    h, w = img.shape[:2]
    s = min(1.0, a.max_display / max(h, w))
    shown = cv2.resize(img, (int(w * s), int(h * s)))
    fields = []
    for spec in a.fields:
        name, kind = spec.split(":")
        if kind not in ("face", "text"):
            raise SystemExit(f"bad kind in {spec}")
        x, y, bw, bh = cv2.selectROI(f"{a.group}: draw '{name}' ({kind})", shown, showCrosshair=False)
        cv2.destroyAllWindows()
        if bw == 0 or bh == 0:
            print(f"skipped {name}")
            continue
        box = [round(x / s), round(y / s), round((x + bw) / s), round((y + bh) / s)]
        fields.append({"name": name, "kind": kind, "box": box})
        cv2.rectangle(shown, (x, y), (x + bw, y + bh), (0, 200, 0) if kind == "face" else (200, 160, 0), 2)

    path = Path(a.json)
    data = json.loads(path.read_text())
    data["groups"][a.group] = {"size": [w, h], "measured_from": Path(a.image).name, "fields": fields}
    path.write_text(json.dumps(data, indent=2) + "\n")
    print(f"{a.group}: {len(fields)} fields, template {w}x{h} -> {path}")


if __name__ == "__main__":
    main()
