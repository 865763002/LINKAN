# Data preparation

This code package does not include dataset images or masks. Obtain BUSI, GlaS, CVC-ClinicDB, BRISC, and ISIC 2018 from their official distribution pages and comply with the corresponding licenses and terms.

## Required layout

```text
data/
├── busi/{train,test}/{images,labels}/
├── glas/{train,test}/{images,labels}/
├── cvc/{train,test}/{images,labels}/
├── brisc/{train,test}/{images,labels}/
└── isic/{train,test}/{images,labels}/
```

Every mask must be a single-channel PNG with the same stem as its image. BUSI, GlaS, and CVC images are stored as PNG. BRISC and ISIC images are stored as JPG while their masks remain PNG.

## Paper reference splits

| Dataset      | Modality       | Target      | Train | Test  |
|---|---|---|---:|---:|
| CVC-ClinicDB | Colonoscopy    | Polyp       |   490 |   122 |
| BUSI         | Breast US      | Tumour      |   518 |   129 |
| GlaS         | Histopathology | Gland       |    85 |    80 |
| BRISC        | Brain MRI      | Tumour      | 3,933 |   860 |
| ISIC 2018    | Dermoscopy     | Skin lesion | 2,594 | 1,000 |

## Preparation notes

- **BUSI**: all 437 benign and 210 malignant lesion images are retained, while the 133 normal images are excluded. No image-level deduplication is applied. Multiple partial masks belonging to the same image are merged by pixel-wise maximum. With the default 80/20 category-stratified split and seed 42, the 647 selected images yield 518 training and 129 test images.
- **GlaS**: official train/test prefixes are used when present. If an alternative release has no official prefixes, the utility falls back to a seeded random split instead of rejecting the dataset.
- **CVC-ClinicDB**: images and masks are paired by filename and split 80/20 using seed 42. Connected dark border regions are removed from masks before binarization.
- **BRISC**: the official segmentation train and test folders are preserved.
- **ISIC 2018**: the official Task 1 training and test image/mask partitions are preserved.
- Masks are binarized to 0/255. Optional offline image resize uses bilinear interpolation; mask resize uses nearest-neighbor interpolation.

The preparation utility recreates the directory layout from the raw distributions:

```bash
python -m src.data.prepare --raw-root raw_data --output-root data \
  --datasets cvc busi glas brisc isic --seed 42
```

The command writes `data/manifest.json`. Each dataset entry records the actual train/test counts, split strategy, paper reference counts, and whether the actual counts match the paper. The BUSI entry additionally records `selected: 647`, `deduplicated: false`, and `multiple_masks_merged: true` for the official release. Reference-count differences are informational and never block preparation; missing files, missing masks, shape mismatches, and invalid split ratios still raise errors because the resulting dataset would be unusable.
