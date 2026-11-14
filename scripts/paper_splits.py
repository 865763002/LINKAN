"""Export and check exact paper split counts without changing source data."""

import argparse
import csv
import hashlib
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from configs import load_dataset_config


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def build_records(root, dataset, protocol, audit=None, require_content_disjoint=False):
    cfg = load_dataset_config(dataset, ROOT)['train']
    pairs = {}
    for pool in ('train', 'test'):
        image_dir = root / dataset / pool / 'images'
        label_dir = root / dataset / pool / 'labels'
        images = sorted(image_dir.glob('*' + cfg['image_ext']))
        expected = protocol['training_pool' if pool == 'train' else 'test']
        if len(images) != expected:
            raise ValueError(f'{dataset}/{pool}: expected {expected} images, found {len(images)}. Prepare the paper split; no rows will be invented.')
        if len(list(label_dir.glob('*.png'))) != expected:
            raise ValueError(f'{dataset}/{pool}: label count differs from the paper protocol')
        if pool == 'train':
            shuffled = list(images)
            random.Random(42).shuffle(shuffled)
            n = max(1, round(len(shuffled) * 0.2))
            validation = {p.name for p in shuffled[-n:]}
        else:
            validation = set()
        records = []
        for image in images:
            label = label_dir / (image.stem + '.png')
            if not label.is_file():
                raise ValueError(f'Missing mask for {dataset}/{pool}/{image.name}')
            if dataset == 'busi' and 'normal' in image.stem.lower():
                raise ValueError('The paper BUSI subset excludes normal images')
            if dataset == 'glas':
                allowed = ({f'train_{i}' for i in range(1, 86)} if pool == 'train' else
                           {f'testA_{i}' for i in range(1, 61)} | {f'testB_{i}' for i in range(1, 21)})
                if image.stem not in allowed:
                    raise ValueError(f'Unexpected official GlaS ID: {image.stem}')
            records.append({'sample_id': image.stem, 'split': 'test' if pool == 'test' else 'validation' if image.name in validation else 'train',
                            'image': image.relative_to(root).as_posix(), 'label': label.relative_to(root).as_posix()})
        pairs[pool] = records
    def hash_record(record):
        record['image_sha256'] = sha256(root / record['image'])
        record['label_sha256'] = sha256(root / record['label'])
        return record
    with ThreadPoolExecutor(max_workers=8) as executor:
        for pool in pairs:
            pairs[pool] = list(executor.map(hash_record, pairs[pool]))
    # IDs need not be globally unique for every dataset, but content overlap must be explicit.
    train_hashes = {r['image_sha256'] for r in pairs['train']}
    overlap = [r['sample_id'] for r in pairs['test'] if r['image_sha256'] in train_hashes]
    if audit is not None:
        audit.update(dataset=dataset, train_test_identical_image_ids=overlap, identical_image_count=len(overlap),
                     policy='Preserve the declared paper pools and report identical image files; do not silently remove cases.')
    if overlap and require_content_disjoint:
        raise ValueError(f'Train/test image-content overlap: {dataset}: {overlap[:8]}')
    if overlap:
        print(f'AUDIT {dataset}: {len(overlap)} identical-image overlaps retained in the declared pools; see content_audit.json.', flush=True)
    return pairs['train'] + pairs['test']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=ROOT / 'data')
    parser.add_argument('--datasets', nargs='+', default=['cvc', 'busi', 'glas', 'brisc', 'isic'])
    parser.add_argument('--output', type=Path, default=ROOT / 'splits/generated')
    parser.add_argument('--require-content-disjoint', action='store_true', help='Reject identical image content across pools instead of retaining and reporting it')
    args = parser.parse_args()
    expected = json.loads((ROOT / 'splits/paper_protocol.json').read_text(encoding='utf-8'))['datasets']
    # Validate every selected dataset before writing any manifest.
    audits = {name: {} for name in args.datasets}
    all_records = {}
    for name in args.datasets:
        print(f'Checking {name} image/mask identities...', flush=True)
        all_records[name] = build_records(args.data_root, name, expected[name], audits[name], args.require_content_disjoint)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, records in all_records.items():
        with (args.output / f'{name}.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
        print(json.dumps({'dataset': name, 'counts': {s: sum(r['split'] == s for r in records) for s in ('train', 'validation', 'test')}}, sort_keys=True))
    audit_path = args.output / 'content_audit.json'
    previous = json.loads(audit_path.read_text(encoding='utf-8')) if audit_path.exists() else {}
    previous.update(audits)
    audit_path.write_text(json.dumps(previous, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
