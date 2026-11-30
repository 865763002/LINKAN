"""Standalone training and inference using LINKAN's shared data protocol."""
import argparse
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('train', 'test'))
    args = parser.parse_args(sys.argv[1:2])
    remaining = sys.argv[2:]
    if any(arg.split('=', 1)[0] in {'--model-name', '--models'} for arg in remaining):
        parser.error('This entry point already selects cswinunetr')
    if args.action == 'train':
        from src.trainer import main as run
    else:
        from src.evaluation import main as run
    sys.argv = [sys.argv[0], '--model-name', 'cswinunetr', *remaining]
    run()


if __name__ == '__main__':
    main()
