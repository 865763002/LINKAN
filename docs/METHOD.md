# Implemented method

LINKAN takes 256×256 RGB input and predicts single-channel segmentation logits. Encoder stage channels are [64,128,256,384,512], with GroupNorm. The restored legacy decoder applies double 3×3 convolutions before and after skip fusion.

- **KIK (`KANInKANBlock`, `linkan.py`):** inner-window KAN, cross-window outer context and gated residual feedback at enc2/enc3/enc4. Window size 8; inner/outer KAN projections and residual feedback enabled.
- **Guided MGPG (`MultiScaleGradientPriorGeneration`, `KIKGuidedMGPG`):** original- and half-scale image gradients are modulated by encoder semantics; produces four scale-aligned priors and a shared boundary prediction. Default guidance width 32, strength initialization 0.1.
- **Gated PBSF (`PBSFGatedFusion`):** encoder/decoder semantic selection, decoder/gradient reliability and boundary-limited protection. Gate width 32, residual scale 0.1, protection mode `learned`. The boundary probability passed into PBSF is detached; its prediction head is still supervised by the edge loss.
- **Outputs:** `main`, `aux_d2`, `aux_d3`, `edge_logits`, `coarse_logits`. Inference uses `main`; boundary predictions still participate inside PBSF. Auxiliary/coarse supervision is training-only.

![Implemented flow](../assets/method.svg)

The diagram summarizes existing implementation. Removed historical dense/depthwise PBSF and unrelated comparison methods are not advertised as released models.
