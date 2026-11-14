# Dataset sources and manuscript splits

| Dataset | Source | Training pool | Test | Rule |
|---|---|---:|---:|---|
| CVC-ClinicDB | [Provider](https://polyp.grand-challenge.org/CVCClinicDB/) | 490 | 122 | 612 images, 80:20 image-level split |
| BUSI | [Dataset article](https://doi.org/10.1016/j.dib.2019.104863), [provider](https://scholar.cu.edu.eg/?q=afahmy/pages/dataset) | 518 | 129 | 647 benign/malignant images; exclude normal |
| GlaS | [Challenge](https://warwick.ac.uk/fac/cross_fac/tia/data/glascontest/), [article](https://doi.org/10.1016/j.media.2016.08.008) | 85 | 80 | Official train; testA 60 + testB 20 |
| BRISC | [Dataset](https://www.kaggle.com/datasets/briscdataset/brisc2025/), [paper](https://arxiv.org/abs/2506.14318) | 3,933 | 860 | Official segmentation-task split |
| ISIC 2018 Task 1 | [Official challenge](https://challenge.isic-archive.com/landing/2018/) | 2,594 | 1,000 | Official training/test pools |

The executable specification is [paper_protocol.json](../splits/paper_protocol.json). `training_pool` includes the validation subset: validation is 20% of that pool, not an extra dataset, and is never drawn from held-out test images.

The [published file manifests](../splits/README.md) contain all 9,811 image/mask identities and checksums for this protocol. Dataset YAMLs also enforce the expected training and test pool counts at the training/evaluation entry points.

`train.split_train_val` sorts paired paths, shuffles with Python `random.Random(42)` and holds out the final `round(N×0.2)` pairs. The validation seed remains 42 for model seeds 42/43/44. Training/validation counts are CVC 392/98, BUSI 414/104, GlaS 68/17, BRISC 3146/787, ISIC 2075/519. These are image-level partitions; patient-, slide- or video-level separation is not claimed without group metadata.

## Prepare the paper pools

Use a fresh destination. Extract source archives into the provider layout expected by `scripts/prepare_datasets.py`: CVC-ClinicDB/{Original,Ground_Truth}, Dataset_BUSI_with_GT/{benign,malignant,normal}, BRISC/segmentation_task/{train,test}/{images,masks}, and the original ISIC Task 1 image/ground-truth folders. GlaS is read directly from its original BMP ZIP.

```bash
python scripts/prepare_paper_data.py --datasets glas --glas-archive /path/to/GlaS.zip --output-root data
python scripts/prepare_paper_data.py --datasets cvc busi brisc isic --raw-root raw_data --output-root data
python scripts/paper_splits.py --data-root data --output splits/generated
```

The paper entry point fixes CVC/BUSI seed 42 and ratio 0.2, preserves official GlaS/BRISC/ISIC test sets, excludes BUSI normal cases, and checks exact counts. BUSI benign/malignant groups are partitioned separately, giving 518/129; multiple masks are merged by pixel-wise OR. It does not silently deduplicate away a case to force an existing cache to match a different count. CVC masks are retained without dark-border cleanup. Existing destination datasets are never overwritten. The older low-level helper also contains historical preprocessing modes; use the paper entry point for this protocol.

## Export file-level manifests

`scripts/paper_splits.py` exports `sample_id,split,image,label,image_sha256,label_sha256` CSV rows. It validates all selected datasets before writing any CSV. Missing masks, wrong counts, BUSI normal cases and wrong GlaS IDs are errors; no missing rows are invented. Cross-pool identical image files are explicitly recorded in `content_audit.json`, while the declared paper pool sizes are retained. Pass `--require-content-disjoint` to reject such overlaps. A newly generated seed-based split is a reproducible implementation of the manuscript protocol, not proof of the membership of an archived training run.

```text
data/<dataset>/train/images/<sample>.<ext>
data/<dataset>/train/labels/<sample>.png
data/<dataset>/test/images/<sample>.<ext>
data/<dataset>/test/labels/<sample>.png
```

RGB images, spatially aligned binary 0/255 masks. PNG inputs for CVC/BUSI/GlaS; JPEG for BRISC/ISIC. Network preprocessing uses bilinear image resize, nearest-neighbor mask resize, ImageNet RGB normalization and no evaluation augmentation.

## Example subset

Two CVC test images and masks are included under `examples/`, with original IDs and hashes in [manifest.json](../examples/manifest.json). They correspond exactly to the new runnable demo panels. They do not reconstruct the entire multi-method manuscript figure. Dataset ownership, citations and original provider conditions remain applicable.
