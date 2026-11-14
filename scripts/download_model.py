"""Download the release model and verify its published SHA-256."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import urllib.request
import urllib.parse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class SafeRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        if redirected is not None and urllib.parse.urlparse(req.full_url).netloc != urllib.parse.urlparse(newurl).netloc:
            redirected.remove_header('Authorization')
        return redirected


def request(url, binary=False):
    headers = {'User-Agent': 'LINKAN-model-download', 'Accept': 'application/octet-stream' if binary else 'application/vnd.github+json'}
    if os.environ.get('GITHUB_TOKEN') and urllib.parse.urlparse(url).hostname in {'api.github.com', 'github.com'}:
        headers['Authorization'] = 'Bearer ' + os.environ['GITHUB_TOKEN']
    return urllib.request.build_opener(SafeRedirect()).open(urllib.request.Request(url, headers=headers), timeout=60)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repository', help='owner/repository; default inferred from git origin')
    parser.add_argument('--url', help='Alternative model attachment URL for anonymous hosting')
    args = parser.parse_args()
    card = json.loads((ROOT / 'checkpoints/linkan_cvc_demo.json').read_text(encoding='utf-8'))
    destination = ROOT / 'checkpoints' / card['file']
    if destination.exists() and hashlib.sha256(destination.read_bytes()).hexdigest() == card['sha256']:
        print('Verified model already exists.')
        return
    if args.url:
        url, binary = args.url, False
    else:
        repository = args.repository
        if repository is None:
            origin = subprocess.check_output(['git', '-C', str(ROOT), 'remote', 'get-url', 'origin'], text=True).strip()
            match = re.search(r'github\.com[:/]([^/]+/[^/]+?)(?:\.git)?$', origin)
            if not match:
                parser.error('Pass --url for a non-GitHub anonymous attachment, or --repository owner/name.')
            repository = match.group(1)
        if not re.fullmatch(r'[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+', repository):
            parser.error('Invalid GitHub repository name.')
        with request(f'https://api.github.com/repos/{repository}/releases/tags/review-demo-v1') as response:
            release = json.load(response)
        assets = [a for a in release['assets'] if a['name'] == card['file']]
        if len(assets) != 1:
            raise ValueError('Expected one released model asset. See checkpoints/README.md.')
        url, binary = assets[0]['url'], True
    temporary = destination.with_suffix('.download')
    digest = hashlib.sha256()
    try:
        with request(url, binary) as response, temporary.open('wb') as output:
            while block := response.read(1024 * 1024):
                digest.update(block)
                output.write(block)
        if digest.hexdigest() != card['sha256']:
            raise ValueError('Downloaded checkpoint SHA-256 mismatch.')
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    print(f'Verified {destination.name}: {card["sha256"]}')


if __name__ == '__main__':
    main()
