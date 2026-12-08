# FREUID 2026: multi-view identity-document fraud detection

[![python](https://img.shields.io/badge/python-3.10%2B-blue)](#quickstart)
[![pytorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)](https://pytorch.org)
[![license](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Late submission to the **FREUID Challenge 2026**, the first competition on identity-document fraud detection
(IJCAI-ECAI 2026, organised with the Microblink Fraud Lab). The task: give every ID document a fraud score,
across physical tampering, GenAI digital edits and print-and-capture attacks, on document types that can be
absent from training.

Instead of one classifier, the pipeline looks at each document **four different ways**, fuses the four
opinions, and sends the borderline cases to a **vision-language model that explains its verdict**.

![pipeline](assets/pipeline.png)

<sub>Editable source: [`assets/pipeline.excalidraw`](assets/pipeline.excalidraw)</sub>

## Pipeline

| Stage | What it does | What it targets |
|---|---|---|
| **0 · Align** | Flattens the card, identifies its document group from the pixel size, loads the group's field boxes | puts documents of different types in a standard position |
| **A · Global view** | DINOv2-L (frozen) + LoRA r16 on attention, patch-level multiple-instance head | overall document authenticity |
| **B · Forensic view** | SRM noise residuals + blockwise DCT energy → EfficientNet → patch MIL head | invisible digital edits and recaptured screens |
| **C · Region experts** | Zoomed 224² crops of the face, text and MRZ fields → one shared expert with a field-kind embedding | small, local edits |
| **D · Template difference** | `[document, |document − mean genuine document of its type|]` → ResNet → patch MIL head | document types never seen in training |
| **1 · Fusion** | Logistic-regression stacker on out-of-fold logits (coefficients stored as JSON) | combining complementary views into one score |
| **2 · VLM judge** | Qwen3-VL + LoRA re-checks documents whose fused score falls in an uncertainty band and returns `{verdict, region, evidence}` | uncertain cases, with a human-readable explanation |
| **Attack factory** | Portrait swap, text copy-move, erase-and-retype, print-and-capture, each with several generators | stops the model from learning one generator's fingerprint |

Every view outputs a document logit **and** patch (or region) logits, so the pipeline also produces a heatmap of
*where* the document looks forged.

### Training

* **Attack factory** (`src/freuid/attacks.py`). Genuine training documents are turned into forgeries on the fly:
  | family | generators |
  |---|---|
  | portrait swap | hard paste · feathered blend · Poisson blending (+ LAB colour transfer) |
  | text edit | glyph copy-move · glyph swap |
  | erase + retype | Telea / Navier-Stokes inpainting, then re-typing in a font sampled from several families |
  | print & capture | moiré · halftone · screen sub-pixels, plus glare, perspective, blur and JPEG |

  Generators can be **held out** (`attacks.exclude`) to measure generalisation to unseen forgery tools, and new
  ones (for example a diffusion inpainting model) plug in with `AttackFactory.register(...)`.
* **Symmetric augmentation.** JPEG, blur and gamma are applied to genuine *and* forged images, so "processed"
  never means "fake".
* **Losses.** Focal BCE + a **low-FPR ranking loss** that pushes attacks above the hardest 1% of genuine
  documents (the region that decides APCER@1%BPCER) + **patch localisation** supervised by the attack masks.
* **Validation.** Stratified 5-fold, or **leave-one-type-out** (`cv.scheme`), where each fold is a document type the
  model never saw.

## Attack-placement metadata (`annotations/type_fields.json`)

`annotations/type_fields.json` stores, for each document group, the template size and the pixel boxes of the face
photos and printed text fields. It holds template geometry only: no fraud or genuine information.

```json
"MAURITIUS/ID": {
  "size": [1585, 1000],
  "fields": [
    {"name": "portrait",       "kind": "face", "box": [74, 243, 529, 851]},
    {"name": "ghost_portrait", "kind": "face", "box": [1158, 653, 1284, 805]},
    {"name": "names",          "kind": "text", "box": [579, 181, 1000, 541]},
    {"name": "sex_dob",        "kind": "text", "box": [578, 582, 1112, 747]},
    {"name": "id_number",      "kind": "text", "box": [73, 858, 630, 980]}
  ]
}
```

![MAURITIUS/ID field boxes](assets/type_fields_mauritius.png)

**One entry per group.** Documents of a group are rendered on a fixed template, so they share its pixel size
(MAURITIUS/ID is 1585×1000). The group is therefore identified from the image size alone
(`TemplateBank.match`), and the boxes are measured once, on one representative genuine image, then scaled to every
image of the group. It is template-level geometry, like the crop windows or keypoints of an augmentation pipeline,
not a per-image annotation.

**Where it is used.**
* *Training:* placing synthetic attacks where they would really happen (the face goes into the portrait box, not
  into the signature), and turning each attack into a pixel mask for the localisation loss.
* *Training and inference:* giving the region experts (C) their crops and the template-difference view (D) its
  per-type reference. Documents whose size matches no group fall back to a tile grid and a self-reference, so
  unseen types are still scored.

**Adding a group.** `scripts/annotate_template.py` opens one genuine image, asks you to draw each field and writes
the group into the JSON; `scripts/render_annotations.py` draws the result for checking. MAURITIUS/ID is annotated;
add the other groups of your data the same way.

**Labels.** Fraud / genuine ground truth comes only from the organiser-provided `train_labels.csv` (and the
published metadata of any external dataset added under `data.extra`). Synthetic forgeries made by the attack factory
are labelled fraud because the code created them; no label of a real image is created or changed.

## Results

Scores use the competition metric as re-implemented in `src/freuid/metric.py` (harmonic mean of AuDET and
APCER@1%BPCER, lower is better). `python -m freuid.stack` writes these tables to `runs/results.md`.

| Model | CV score | AuDET | APCER@1%BPCER | Leave-one-type-out | Private LB |
|---|---|---|---|---|---|
| A · global | | | | | |
| A + B forensic | | | | | |
| A + B + C region experts | | | | | |
| A + B + C + D template diff | | | | | |
| + VLM judge | | | | | |

## Quickstart

```bash
pip install -r requirements.txt          # + requirements-vlm.txt for the VLM judge
make test                                # 26 tests, CPU, synthetic documents, ~30 s
```

Put the competition data in `data/freuid/` (see [`data/README.md`](data/README.md)) and set the column names in
`configs/default.yaml`. Then:

```bash
make templates                           # stage 0: clean per-type templates -> runs/templates.npz
make train VIEW=global FOLD=0            # one view, one fold  (or: make train-all)
make stack                               # stage 1: fusion + results tables
make submit                              # stages 0-1 (+2 if infer.vlm.enabled) -> submission.csv
```

VLM judge (optional, GPU):

```bash
python scripts/export_vlm_data.py --n 20000 --out runs/vlm_data     # targets written from attack metadata
python scripts/train_vlm_judge.py --data runs/vlm_data/train.jsonl --out runs/vlm_judge
make submit SET="infer.vlm.enabled=true"
```

### Docker

```bash
docker build -t freuid .
docker run --gpus all --network none -v $PWD/data:/app/data -v $PWD/runs:/app/runs freuid make submit
```

## Repository

```
├── annotations/type_fields.json   template geometry per document group
├── assets/                        pipeline diagram (png + excalidraw), annotation figure
├── configs/default.yaml           paths, views, attacks, training and inference settings
├── scripts/
│   ├── annotate_template.py       draw field boxes for a new document group
│   ├── build_templates.py         register + median genuine documents -> per-type templates
│   ├── render_annotations.py      draw a group's boxes on a blank card
│   ├── export_vlm_data.py         SFT data for the VLM judge from the attack factory
│   ├── train_vlm_judge.py         LoRA fine-tuning of the judge
│   └── run_all.sh                 templates -> 4 views x 5 folds -> fusion -> submission
├── src/freuid/
│   ├── align.py                   card rectification, ORB + RANSAC registration
│   ├── attacks.py                 attack factory (4 families, 10 generators, plug-in API)
│   ├── data.py                    tables, folds, letterbox, training dataset
│   ├── forensic.py                SRM residuals + DCT energy stem
│   ├── lora.py                    dependency-free LoRA
│   ├── losses.py                  focal BCE, low-FPR ranking, patch localisation
│   ├── metric.py                  AuDET, APCER@1%BPCER, harmonic mean
│   ├── models/                    the four views and the patch MIL head
│   ├── fusion.py · stack.py       stacker and results tables
│   ├── train.py · infer.py        training and submission
│   ├── templates.py               document groups and field boxes
│   └── vlm_judge.py               prompt, targets, parsing, inference
└── tests/                         synthetic-document tests of every component and the full pipeline
```

## Notes

* The metric is re-implemented from its definition; check it against the official implementation before comparing
  numbers with the leaderboard.
* The VLM judge (`vlm_judge.py`, `scripts/train_vlm_judge.py`) needs a GPU and the packages in
  `requirements-vlm.txt`; it is not covered by the CPU test suite.
* Checkpoints store trainable weights only (LoRA, heads, CNN views); the frozen DINOv2 weights are reloaded from timm.

## Acknowledgements

Thanks to the FREUID organisers (Microblink Fraud Lab, IJCAI-ECAI 2026) for the dataset and benchmark. The
template-guided attack placement and the focus on generator fingerprints build on the solutions participants
published after the challenge. Built with [timm](https://github.com/huggingface/pytorch-image-models),
DINOv2 and Qwen3-VL.

## License

Code: MIT. The FREUID data and any external dataset are not redistributed here; follow their own terms.
