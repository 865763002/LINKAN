# Data Preparation

Obtain each dataset from its original distributor. Place downloaded archives in
`raw_data/` or place prepared image-mask pairs under `data/` in this layout.

```text
data/
├── busi/{train,test}/{images,labels}/
├── glas/{train,test}/{images,labels}/
├── cvc/{train,test}/{images,labels}/
├── brisc/{train,test}/{images,labels}/
└── isic/{train,test}/{images,labels}/
```

| Configuration | Dataset | Modality | Input extension |
| --- | --- | --- | --- |
| `busi` | BUSI | Breast ultrasound | PNG |
| `glas` | GlaS | Histopathology | PNG |
| `cvc` | CVC-ClinicDB | Colonoscopy | PNG |
| `brisc` | BRISC | Brain MRI | JPG |
| `isic` | ISIC 2018 | Dermoscopy | JPG |

Each image requires a single-channel PNG mask with the same filename stem.
The validation subset is selected from the training directory according to
the dataset configuration. Inspect the preparation manifest to confirm the
actual sample counts and split strategy before comparing experiments.

## Prepare the datasets

Run from the repository root.

```bash
python -m src.data.prepare --raw-root raw_data --output-root data --datasets cvc busi glas brisc isic --seed 42
```

The command writes `data/manifest.json` with the preparation and validation results.
The default GlaS workflow creates a seeded split. To prepare the official GlaS
train/test split from the original BMP archive, use a fresh output directory.

```bash
python -m src.data.prepare --datasets glas --glas-archive raw_data/GlaS.zip --output-root data/glas_official
```

For the official split, point `data.data_root`, `test.test_image_dir`, and
`test.test_label_dir` in [the GlaS config](../configs/glas.yaml) to the generated
`data/glas_official/glas/` tree.

## Check the dataset

```bash
python scripts/check_runtime.py --configs busi --data-only
```
