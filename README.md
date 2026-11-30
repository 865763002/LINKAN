# LINKAN

LINKAN is a PyTorch encoder-decoder for 2D medical image segmentation. It combines
multiscale gradient priors, boundary-guided skip fusion, and hierarchical local-global
feature modeling. The repository includes configurations for BUSI, GlaS,
CVC-ClinicDB, BRISC, and ISIC 2018.

## Design Motivation

<p align="center">
  <img src="figs/strengths_and_challenges.png" width="700" alt="Three segmentation challenges and the corresponding LINKAN modules">
</p>

- **Multi-scale Gradient Prior Generation (MGPG)** extracts directional gradients to guide segmentation of structures with weak boundaries or varying scales.
- **Prediction-conditioned Boundary-guided Skip Fusion (PBSF)** uses gradient priors and boundary predictions to protect structural information during skip fusion.
- **KAN-in-KAN (KIK)** uses nested window-based KAN blocks to combine local and global context.

## Overall Architecture

![LINKAN encoder-decoder with three KIK stages, MGPG, and PBSF skip connections](figs/structure.png)

Three encoder stages use KIK blocks and provide features that guide MGPG. At each
skip connection, PBSF combines decoder semantics, scale-matched gradient priors,
and a shared boundary prediction. Auxiliary heads provide supervision during training.

## Installation

Run both commands from the repository root.

```bash
python -m pip install -r requirements.txt
python main.py --mode train --config configs/busi.yaml --device cpu --dry-run
```

The second command builds the model without reading dataset files.

## Data Preparation

See the [data preparation guide](data/README.md) for the expected image and mask
layout, supported datasets, and preparation commands. Obtain the datasets from
their original distributors.

## Training

```bash
python main.py --mode train --config configs/busi.yaml --device cuda:0 --seed 42 --run-name busi_seed42
```

Weights, logs, and reports for this run are written to
`outputs/linkan/busi/busi_seed42/`.

## Testing

```bash
python main.py --mode test --config configs/busi.yaml --device cuda:0 --checkpoint outputs/linkan/busi/busi_seed42/linkan_best.pth
```

See the [experiment guide](docs/experiments.md) for ablations, baseline comparisons,
external evaluation, and checkpoint migration. Use the
[visualization notebook](notebooks/view.ipynb) to inspect data and predictions.
