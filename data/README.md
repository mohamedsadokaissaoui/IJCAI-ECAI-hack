# Data (not included)

Download the FREUID Challenge 2026 data from the competition page (join the competition first) and place it as:

```
data/freuid/
├── train_labels.csv     # one row per training image: id, label (1 = fraud, 0 = bona fide), document type
├── train/               # training images
└── test/                # test images to score
```

Column names differ between releases: set `data.id_col`, `data.label_col` and `data.type_col` in
`configs/default.yaml` to match `train_labels.csv`.

Optional external data (for example an identity-document dataset with its own labels) can be added under
`data.extra` once it is indexed into a CSV with `id, label, doc_type` columns. Respect each dataset's license; none
of the data is redistributed in this repository.
