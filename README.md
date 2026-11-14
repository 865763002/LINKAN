# LINKAN

**Local–Global Interactive Nested KAN for Medical Image Segmentation**

Review implementation with a trained inference model, example data, training code and manuscript tables.

![Method overview](assets/method.svg)

## Quick start

Local validation used Python 3.12 and PyTorch 2.4.1. Install the appropriate PyTorch build for your platform, then the remaining dependencies:

```bash
python -m pip install torch==2.4.1 torchvision==0.19.1
python -m pip install -r requirements.txt
python scripts/download_model.py
python infer.py --input examples/images --output outputs/demo --device cpu
```

The model is distributed as the uncompressed `linkan_cvc_demo.pth` asset in release `review-demo-v1`, rather than committed as a large Git file. The downloader infers this repository from Git origin and verifies SHA-256. For an anonymous attachment, use `python scripts/download_model.py --url <attachment-url>`. A private GitHub repository requires authorized access; an anonymous mirror must also provide accessible model hosting.

Ground truth is optional. For masks, overlays and per-image metrics:

```bash
python infer.py --input examples/images --labels examples/labels --output outputs/demo --device cuda:0
```

![Real model inference: image / ground truth / prediction / overlay](assets/demo.png)

Outputs are binary masks (0/255), 16-bit probability PNGs (divide by 65535), overlays, panels and `inference.json`. Their grid is the checkpoint's transformed 256×256 input, not original image geometry. Single-image input is supported by passing its filename to `--input`.

**Demo model:** full LINKAN, CVC, seed 42, trained for 100 epochs, best epoch 97. This real pretrained model is provided for inference and is not the 500-epoch model underlying the manuscript tables. See the [model card](checkpoints/README.md).

## Code map

```text
LINKAN/
├── infer.py                     # image-only inference, optional ground truth
├── linkan.py                    # KIK, guided MGPG, gated PBSF
├── kan.py, fusion.py             # KAN primitives and feature operations
├── train.py, loss.py             # executable training loop and objective
├── test.py, metrics.py           # full paired evaluation
├── dataset.py                   # RGB image / binary mask contract
├── experiment_utils.py          # hashes and run provenance
├── models/                      # proposed model construction and adapters
├── configs/                     # shared settings and five dataset overrides
├── splits/paper_protocol.json    # exact manuscript pool and validation counts
├── scripts/                     # data preparation, split export, resume, download
├── checkpoints/                 # model card; weights downloaded separately
├── examples/                    # two attributed real CVC image/mask pairs
├── assets/                      # method diagram and reproducible demo panels
├── results/                     # nine manuscript tables: Markdown, CSV, LaTeX
└── docs/                        # method, data, training, validation
```

The proposed model is included. Unrelated comparison implementations and research history are omitted.

## Datasets and paper protocol

| Dataset | Training pool | Test | Training / validation inside pool |
|---|---:|---:|---:|
| CVC-ClinicDB | 490 | 122 | 392 / 98 |
| BUSI (benign + malignant) | 518 | 129 | 414 / 104 |
| GlaS (official) | 85 | 80 | 68 / 17 |
| BRISC (segmentation task) | 3,933 | 860 | 3,146 / 787 |
| ISIC 2018 Task 1 | 2,594 | 1,000 | 2,075 / 519 |

The 68/17 GlaS split is internal training/validation; all 80 official test images remain held out. Sources, preparation commands and file-level split export are in [DATASETS.md](docs/DATASETS.md).

## Training and reported results

The manuscript protocol is 500 epochs, batch 8, AdamW, three independent seeds. Detailed parameters and executable commands: [TRAINING.md](docs/TRAINING.md).

[Main comparison](results/main_table_01.md) · [Core ablations](results/main_table_02.md) · [KIK positions](results/main_table_03.md) · [KIK structure](results/main_table_04.md) · [All tables](results/README.md)

Tables are transcribed from the selected manuscript, not recomputed by the demo. The [validation record](docs/VALIDATION.md) separates inference/engineering checks from formal benchmark evidence. The [example manifest](examples/manifest.json) records sample IDs, sources and hashes.

## Usage and attribution

No code license has been selected yet; see [LICENSE_NOTICE.md](LICENSE_NOTICE.md). Dataset ownership and original provider terms remain applicable. This repository's GitHub URL and commit history are not an anonymous review link; use a separately checked anonymous mirror when required.
