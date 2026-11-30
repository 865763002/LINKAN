"""Standalone entry points using the same data, training and evaluation contracts."""

import argparse
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('train', 'test', 'check'))
    # Pass subcommand --help through to the shared train/test/check parser.
    args = parser.parse_args(sys.argv[1:2])
    remaining = sys.argv[2:]
    if any(arg.split('=', 1)[0] in {'--model-name', '--models'} for arg in remaining):
        parser.error('This entry point already selects MedCLIPSeg')
    if args.action == 'check':
        from scripts.check_runtime import main as run
        selector = ['--models', 'medclipseg']
    elif args.action == 'train':
        from src.trainer import main as run
        selector = ['--model-name', 'medclipseg']
    else:
        from src.evaluation import main as run
        selector = ['--model-name', 'medclipseg']
    sys.argv = [sys.argv[0], *selector, *remaining]
    run()


if __name__ == '__main__':
    main()
