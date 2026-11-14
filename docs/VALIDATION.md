# Validation scope

Verified in an existing Windows/Python3.12.4/PyTorch2.4.1+cu124 environment with Albumentations2.0.8; a fresh Linux installation has not been validated.

- 31,285,295 model parameters, 449 strictly loaded state entries, weights-only public checkpoint.
- Curated and original model constructors produced identical logits on a fixed 64×64 input with the same weights.
- CPU inference with ground truth and CUDA inference without labels completed for both real CVC examples.
- Earlier CPU/CUDA comparisons differed by one thresholded pixel per 256×256 sample; bit-identical cross-device output is not promised.
- A limited full training-path check used three training-pool images and one batch/epoch, including validation and checkpoint saving. This checks execution, not convergence or formal segmentation performance.

The supplied 100-epoch model and two-image demo do not establish the manuscript's 500-epoch, three-seed benchmark results. The manuscript tables retain separate provenance.
