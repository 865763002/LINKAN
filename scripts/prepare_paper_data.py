"""Prepare the manuscript train/test pools into a fresh output directory."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import prepare_datasets as prep
from scripts.paper_splits import build_records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-root', type=Path, default=Path('raw_data'))
    parser.add_argument('--output-root', type=Path, default=Path('data'))
    parser.add_argument('--datasets', nargs='+', default=['cvc', 'busi', 'glas', 'brisc', 'isic'])
    parser.add_argument('--glas-archive', type=Path)
    args = parser.parse_args()
    if 'glas' in args.datasets and args.glas_archive is None:
        parser.error('Official GlaS requires --glas-archive; random resplitting is not allowed')
    protocol = json.loads((ROOT / 'splits/paper_protocol.json').read_text(encoding='utf-8'))['datasets']
    for name in args.datasets:
        if name not in protocol:
            parser.error(f'Unknown dataset: {name}')
        if (args.output_root / name).exists():
            raise FileExistsError(f'{args.output_root / name}: use a fresh destination; existing data are never overwritten')
    args.output_root.mkdir(parents=True, exist_ok=True)
    for name in args.datasets:
        if name == 'glas':
            if args.glas_archive is None:
                parser.error('Official GlaS requires --glas-archive; random resplitting is not allowed')
            report = prep.prepare_glas_official(args.glas_archive, args.output_root)
        elif name == 'busi':
            items = [item for item in prep.collect_busi_items(args.raw_root) if item[3] in {'benign', 'malignant'}]
            if len(items) != 647:
                raise ValueError(f'Expected 647 BUSI benign/malignant images, got {len(items)}')
            train, test = prep.split_items_by_group(items, 0.2, 42)
            prep.write_busi_split(args.output_root / name, 'train', train)
            prep.write_busi_split(args.output_root / name, 'test', test)
            report = {'dataset': name, 'train': len(train), 'test': len(test), 'normal_excluded': True}
        elif name == 'cvc':
            report = prep.prepare_cvc(args.raw_root, args.output_root, 0.2, 42, clean_mask_border=False)
        elif name == 'brisc':
            report = prep.prepare_brisc(args.raw_root, args.output_root)
        else:
            report = prep.prepare_isic(args.raw_root, args.output_root)
        build_records(args.output_root, name, protocol[name])
        print(json.dumps(report))
    print('Preparation passed. Export file manifests with scripts/paper_splits.py.')


if __name__ == '__main__':
    main()
