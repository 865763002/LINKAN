import argparse
from pathlib import Path

from src.models import build_model
from src.trainer import test_model, train_model
from src.utils import count_parameters, load_config, resolve_device, set_seed


def build_parser():
    parser = argparse.ArgumentParser(description="LINKAN medical image segmentation")
    parser.add_argument("--config", default="configs/busi.yaml", help="Dataset YAML path or preset name.")
    parser.add_argument("--mode", choices=("train", "test"), required=True)
    parser.add_argument("--checkpoint", help="Checkpoint path required in test mode.")
    parser.add_argument("--device", default="cuda", help="cpu, cuda, or a device such as cuda:0.")
    parser.add_argument("--output-root", default="outputs")
    parser.add_argument("--run-name")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-test", action="store_true", help="Skip automatic best/last testing after training.")
    parser.add_argument("--num-workers", type=int, help="Override train and test DataLoader workers.")
    parser.add_argument("--batch-size-test", type=int, help="Override test batch size.")
    parser.add_argument("--hd95-workers", type=int)
    parser.add_argument("--bootstrap-repeats", type=int, help="With-replacement Bootstrap repeats (paper: 1000).")
    parser.add_argument("--bootstrap-seed", type=int, help="Bootstrap random seed (paper supplement: 42).")
    parser.add_argument("--max-saved-predictions", type=int, default=20)
    parser.add_argument("--save-all-predictions", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Parse config and instantiate LINKAN without reading data.")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.mode == "test" and not args.checkpoint and not args.dry_run:
        parser.error("--checkpoint is required in test mode")
    if args.num_workers is not None and args.num_workers < 0:
        parser.error("--num-workers must be non-negative")
    if args.batch_size_test is not None and args.batch_size_test < 1:
        parser.error("--batch-size-test must be at least 1")
    if args.hd95_workers is not None and args.hd95_workers < 1:
        parser.error("--hd95-workers must be at least 1")
    if args.bootstrap_repeats is not None and args.bootstrap_repeats < 1:
        parser.error("--bootstrap-repeats must be at least 1")

    project_root = Path(__file__).resolve().parent
    bundle = load_config(args.config, project_root)
    if args.num_workers is not None:
        bundle["train"]["num_workers"] = args.num_workers
        bundle["test"]["num_workers"] = args.num_workers
    if args.batch_size_test is not None:
        bundle["test"]["batch_size"] = args.batch_size_test
    if args.bootstrap_repeats is not None:
        bundle["test"]["bootstrap_repeats"] = args.bootstrap_repeats
    if args.bootstrap_seed is not None:
        bundle["test"]["bootstrap_seed"] = args.bootstrap_seed

    set_seed(int(bundle["train"]["seed"]), bool(bundle["train"].get("deterministic", True)))
    device = resolve_device(args.device)
    if args.dry_run:
        model = build_model(bundle["train"])
        total, trainable = count_parameters(model)
        print(f"Dry run OK: mode={args.mode}, dataset={bundle['name']}, total={total:,}, trainable={trainable:,}")
        return 0

    if args.mode == "train":
        result = train_model(
            bundle,
            project_root,
            device,
            output_root=args.output_root,
            run_name=args.run_name,
            resume=args.resume,
        )
        print(f"Best checkpoint: {result['best_checkpoint']}")
        print(f"Last checkpoint: {result['last_checkpoint']}")
        if not args.skip_test:
            for label, checkpoint in (
                ("best", result["best_checkpoint"]),
                ("last", result["last_checkpoint"]),
            ):
                test_model(
                    bundle,
                    project_root,
                    device,
                    checkpoint,
                    result_dir=result["run_dir"] / f"test_{label}",
                    max_saved_predictions=args.max_saved_predictions,
                    save_all_predictions=args.save_all_predictions,
                    hd95_workers=args.hd95_workers,
                )
    else:
        test_model(
            bundle,
            project_root,
            device,
            args.checkpoint,
            max_saved_predictions=args.max_saved_predictions,
            save_all_predictions=args.save_all_predictions,
            hd95_workers=args.hd95_workers,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
