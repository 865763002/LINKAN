# Training and evaluation

The executable training loop, losses and dataset code are included. The manuscript protocol is 500 epochs, batch size 8, independent seeds 42/43/44, AdamW with learning rate 1e-4, weight decay 1e-4, betas (0.9,0.999), eps 1e-8, and cosine decay to 1e-6. Each training run uses one GPU. The manuscript reports NVIDIA A100 experiments.

Images are 256×256 RGB, normalized with ImageNet mean [0.485,0.456,0.406] and std [0.229,0.224,0.225]. Augmentation probabilities in `configs/common.yaml`: horizontal/vertical flips 0.5, rotate90 0.5, affine 0.2 (±30°, scale 0.8–1.2), noise 0.1, blur 0.2, brightness/contrast 0.15, gamma 0.3.

Region loss is 0.5 BCE + 0.5 soft Dice. Supervision weights are main=1, aux_d2=0, aux_d3=0.05, edge=0.05, coarse=0.05. The edge target is a 3×3 morphological gradient, with 0.5 BCE + 0.5 Dice and positive BCE weight 5. Coarse loss averages two coarse predictions. Best checkpoints maximize mean validation Dice.

1. Prepare the [paper data pools](DATASETS.md), export and check the manifests.
2. Update the relative data paths in the dataset YAML if necessary.
3. Train each seed with an explicit new run name:

```bash
for seed in 42 43 44; do
  python train.py --config cvc --model-name linkan --device cuda:0 \
    --seed "$seed" --epochs 500 --batch-size 8 --num-workers 8 \
    --run-name "review_500e_seed${seed}" --output-root outputs
done
```

Change `cvc` to the desired dataset. Validation membership is fixed with seed42 independently of initialization seeds. Do not reuse a run directory after changing the model or split.

```bash
python test.py --config cvc --model outputs/linkan/cvc/review_500e_seed42/linkan_best.pth --device cuda:0
python scripts/resume_train.py --config cvc --model-name linkan --run-name review_500e_seed42 --output-root outputs --device cuda:0 --epochs 500 --batch-size 8 --resume
```

Training normally evaluates best/last checkpoints after completion. The portable demo model omits optimizer/scheduler states and cannot resume training.

Dice and IoU are per-image metrics averaged over the complete test set, threshold sigmoid(logits)>0.5, on the transformed input grid. HD95 uses pooled bidirectional surface distances with one-pixel spacing unless configured otherwise. Empty-mask Dice/IoU remain included; default HD95 excludes empty cases and reports coverage plus diagonal-penalty sensitivity. Units are pixels, not millimeters. Three independent runs use sample standard deviation (`ddof=1`). Diagnostic outlier reports do not replace full test results.
