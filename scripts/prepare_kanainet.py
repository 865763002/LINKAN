"""Prepare the official torchvision ImageNet ConvNeXt-Tiny encoder for KAN-AINet."""

import argparse
import hashlib
import json
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
NAME = 'convnext_tiny-983f1562.pth'
SHA256 = '983f1562536e84ff750a1576fb08e54de751dbf2e17c0d8a4a13704341fdcd3d'
URL = f'https://download.pytorch.org/models/{NAME}'


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets-dir', type=Path, default=ROOT / 'pretrained/kanainet')
    parser.add_argument('--proxy')
    args = parser.parse_args()
    args.assets_dir.mkdir(parents=True, exist_ok=True)
    target = args.assets_dir / NAME
    if not target.exists() or digest(target) != SHA256:
        partial = target.with_suffix('.pth.part')
        offset = partial.stat().st_size if partial.exists() else 0
        headers = {'Range': f'bytes={offset}-'} if offset else {}
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({'https': args.proxy}) if args.proxy else urllib.request.ProxyHandler())
        with opener.open(urllib.request.Request(URL, headers=headers), timeout=60) as response:
            append = offset > 0 and response.status == 206
            if append and not response.headers.get('Content-Range', '').startswith(f'bytes {offset}-'):
                raise ValueError('Server returned an unexpected resume range')
            with partial.open('ab' if append else 'wb') as stream:
                while block := response.read(1024 * 1024):
                    stream.write(block)
        if digest(partial) != SHA256:
            raise ValueError('Official checkpoint hash mismatch; inspect the partial file and retry')
        partial.replace(target)
    manifest = {'url': URL, 'torchvision_weights': 'ConvNeXt_Tiny_Weights.IMAGENET1K_V1',
                'sha256': digest(target), 'bytes': target.stat().st_size}
    (args.assets_dir / 'assets_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
