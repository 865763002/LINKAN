"""Check YAML, real data pairs, and one model optimization step without training a full run."""

import argparse
import copy
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import torch

from configs import MAIN_MODEL_NAME, load_dataset_config
from src.data.dataset import collect_paired_dirs
from src.models.losses import build_loss
from src.models import build_model
from src.models.common import model_architecture_contract, model_input_contract
from src.trainer import make_loader, model_version, set_seed, split_train_val


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configs", nargs="+", default=["brisc", "busi", "cvc", "glas", "isic"])
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--ablation", help="CVC/GlaS LINKAN variant from scripts/ablation_variants.py.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--data-only", action="store_true")
    parser.add_argument("--synthetic-only", action="store_true",
                        help="Skip data access and check model optimization on synthetic tensors only.")
    parser.add_argument("--sample-only", action="store_true", help="Check all pair names; decode only first real sample per split.")
    parser.add_argument("--batch-size", type=int, default=1, help="Batch size for each model optimization check.")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.synthetic_only and (args.data_only or args.sample_only):
        parser.error("--synthetic-only cannot be combined with --data-only or --sample-only")
    if args.ablation and args.models not in (None, [MAIN_MODEL_NAME]):
        parser.error("--ablation requires LINKAN")
    model_version(PROJECT_ROOT)
    full_configs = []
    for config in args.configs:
        full = load_dataset_config(config)
        if args.ablation:
            from scripts.ablation_variants import apply_ablation
            try:
                full = apply_ablation(full, args.ablation)
            except ValueError as exc:
                parser.error(str(exc))
        full_configs.append(full)
        if args.synthetic_only:
            print(f"[Scope] {full['name']}: synthetic model check only; no real data validated", flush=True)
            continue
        cfg, test = full["train"], full["test"]
        counts = {}
        for split, image_dir, label_dir in (
            ("train", Path(cfg["data_root"]) / cfg["img_subdir"], Path(cfg["data_root"]) / cfg["label_subdir"]),
            ("test", test["test_image_dir"], test["test_label_dir"]),
        ):
            if not Path(image_dir).is_dir() or not Path(label_dir).is_dir():
                raise FileNotFoundError(f"Missing {split} data: {image_dir}, {label_dir}")
            images, labels = collect_paired_dirs(str(image_dir), str(label_dir), cfg["image_ext"], cfg["label_ext"],
                                                validate_files=not args.sample_only)
            if not images or len(images) != len(list(Path(image_dir).glob(f"*{cfg['image_ext']}"))):
                raise ValueError(f"Empty or invalid image/mask pairs: {image_dir}")
            if split == "train":
                split_train_val(images, labels, cfg["validation"]["ratio"], cfg["validation"]["seed"])
            counts[split] = len(images)
            # Exercise both augmentation and evaluation transforms on actual samples.
            sample_cfg = dict(cfg, batch_size=1, num_workers=0, drop_last=False)
            batch = next(iter(make_loader(images[:1], labels[:1], sample_cfg, train=split == "train")))
            if batch["image"].shape[1] != int(cfg["in_channels"]) or batch["label"].shape[1] != 1:
                raise ValueError("Image or binary mask channel contract mismatch")
        scope = "pair_names+first_sample" if args.sample_only else "all_decoded"
        print(f"PASS {full['name']}: {json.dumps(counts)}, scope={scope}", flush=True)
    if args.data_only:
        return
    device = torch.device(args.device)
    for full, name in ((full, name) for full in full_configs
                       for name in (args.models or [full["train"]["model_name"]])):
        cfg = copy.deepcopy(full["train"])
        cfg["model_name"] = name
        set_seed(int(cfg["seed"]), bool(cfg.get("deterministic", True)))
        model = build_model(cfg).to(device).train()
        print(f"[Architecture] {json.dumps(model_architecture_contract(model))}", flush=True)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        resize = cfg.get("crop") or cfg["resize"]
        height, width = resize if isinstance(resize, (list, tuple)) else (resize, resize)
        inputs = torch.randn(args.batch_size, cfg["in_channels"], height, width, device=device)
        target = torch.zeros(args.batch_size, cfg["out_channels"], height, width, device=device)
        target[:, :, height // 4:height // 2, width // 4:width // 2] = 1
        loss, _ = build_loss(cfg).to(device)(model(inputs), target)
        if not torch.isfinite(loss):
            raise ValueError(f"Non-finite loss: {name}")
        loss.backward()
        if not all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):
            raise ValueError(f"Non-finite gradients: {name}")
        optimizer.step()
        memory = (torch.cuda.max_memory_allocated(device) / 2**20) if device.type == "cuda" else None
        print(f"PASS {full['name']}/{name}: forward/backward/optimizer, batch={args.batch_size}, "
              f"loss={loss.item():.6f}, peak_allocated_mib={memory}, "
              f"input={json.dumps(model_input_contract(model, cfg))}", flush=True)
        del model, optimizer, loss, inputs, target
        if device.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
