"""Train or evaluate LINKAN using a dataset configuration."""

import argparse


def main(argv=None):
    selector = argparse.ArgumentParser(
        description=__doc__,
        epilog="Run with --mode train --help or --mode test --help for mode-specific options.",
        add_help=False,
        allow_abbrev=False,
    )
    selector.add_argument("--mode", choices=("train", "test"))
    selector.add_argument("--dry-run", action="store_true", help="Build the model without reading dataset files.")
    selector.add_argument("-h", "--help", action="store_true", help="Show help.")
    options, arguments = selector.parse_known_args(argv)
    if options.mode is None:
        if options.help:
            selector.print_help()
            return 0
        selector.error("--mode is required")

    if options.mode == "train":
        from src.trainer import build_parser, main as run
    else:
        from src.evaluation import build_parser, main as run

    if options.help:
        return run(["--help", *arguments])
    if not options.dry_run:
        return run(arguments)

    from configs import load_dataset_config
    from src.models import build_model

    parser = build_parser()
    args = parser.parse_args(arguments)
    config = load_dataset_config(args.config, model_name=args.model_name)
    if options.mode == "train" and args.ablation:
        from scripts.ablation_variants import apply_ablation

        config = apply_ablation(config, args.ablation)

    model = build_model(config["train"])
    parameters = sum(parameter.numel() for parameter in model.parameters())
    print(f"Dry run OK: mode={options.mode}, dataset={config['name']}, "
          f"model={config['train']['model_name']}, parameters={parameters:,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
