# LINKAN

Accurate medical image segmentation is hindered by three fundamental limitations: weak object boundaries compounded by scale variations, unselective skip connections that propagate encoder noise into the decoder, and insufficient local–global interaction in standard CNN and Transformer encoders. We present **LINKAN**, an encoder–decoder segmentation framework that addresses each limitation with a dedicated component. Multi-scale Gradient Prior Generation (MGPG) extracts directional gradient features across scales to supply structural boundary priors. Prediction-conditioned Boundary-guided Skip Fusion (PBSF) replaces standard skip connections with boundary-aware, prediction-conditioned fusion gates. KAN-in-KAN (KIK) blocks enable hierarchical local–global interaction through nested window-based KAN processing. We evaluate LINKAN on five public medical image datasets: BUSI, GlaS, CVC-ClinicDB, BRISC, and ISIC 2018.


## Design Motivation

<p align="center">
  <img src="figs/strengths_and_challenges.png" width="700">
</p>

The left panel summarizes three core limitations in medical image segmentation: weak boundaries compounded by scale variations, unselective skip connections that transmit encoder noise to the decoder, and insufficient local–global interaction in conventional CNN and Transformer designs. The right panel illustrates the three LINKAN components that address each limitation: MGPG for multi-scale gradient priors, PBSF for prediction-conditioned boundary-guided skip fusion, and KAN-in-KAN for hierarchical local–global interaction.


## Overall Architecture of LINKAN

![Overall architecture of LINKAN.](figs/structure.png)

Given an input medical image, LINKAN first applies the MGPG branch to extract directional gradient features at multiple scales, producing structural boundary priors. The encoder applies paired convolution blocks with optional KIK semantic blocks for hierarchical local–global feature modeling. At each decoder stage, a PBSF module fuses gradient priors and a coarse prediction from the preceding stage into the skip connection before feature concatenation. The decoder recovers spatial resolution through paired convolution blocks, with auxiliary prediction heads at intermediate stages providing deep supervision during training.

We implemented this architecture using **PyTorch**.


## Installation

```bash
pip install -r requirements.txt
```


## Data Preparation

Dataset images and masks are not included. Prepare BUSI, GlaS, CVC-ClinicDB, BRISC, and ISIC 2018 according to [data/README.md](data/README.md) and place them under `data/<dataset>/train/` and `data/<dataset>/test/`. The preparation utility defaults to the paper protocol while adapting to the samples actually present in each dataset release. It records count differences in `data/manifest.json` instead of stopping solely because a release does not match the paper's reference counts.


## Training

```bash
python main.py --config configs/busi.yaml --mode train
```


## Testing

```bash
python main.py --config configs/busi.yaml --mode test \
  --checkpoint outputs/busi/<run_name>/checkpoints/linkan_best.pth
```
