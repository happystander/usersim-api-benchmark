#!/usr/bin/env python3
"""Fetch only the three authorized public Amazon2023 interaction/metadata archives."""
from __future__ import annotations

import argparse
from datetime import datetime
import gzip
import hashlib
import json
import os
from pathlib import Path
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data/raw/Amazon2023_candidate3'
CATEGORIES = ('Industrial_and_Scientific', 'Video_Games', 'Office_Products')
PREFIX = 'https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/'


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def atomic(path, data):
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('w') as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n'); f.flush(); os.fsync(f.fileno())
    tmp.replace(path)


def fetch(category, kind, core='5core'):
    directory = OUT if core == '5core' or kind == 'metadata' else ROOT / 'data/raw/Amazon2023_candidate3_0core'
    directory.mkdir(parents=True, exist_ok=True)
    name = category + '.csv.gz' if kind == 'interactions' else 'meta_' + category + '.jsonl.gz'
    tail = 'benchmark/' + core + '/rating_only/' + name if kind == 'interactions' else 'raw/meta_categories/' + name
    url, target = PREFIX + tail, directory / name
    proof = target.with_name(target.name + '.source.json')
    if target.exists():
        if not proof.exists():
            raise RuntimeError('Untracked existing dataset: ' + str(target))
        prior = json.loads(proof.read_text())
        if prior['url'] != url or prior['sha256'] != digest(target) or prior['bytes'] != target.stat().st_size:
            raise RuntimeError('Existing source identity changed: ' + str(target))
        print(json.dumps({'event': 'already_complete', 'category': category, 'kind': kind}), flush=True)
        return
    temporary = target.with_name(target.name + '.partial')
    request = urllib.request.Request(url, headers={'User-Agent': 'Amazon2023-research-dataset-preparation/1.0'})
    started, last, size = time.monotonic(), time.monotonic(), 0
    with urllib.request.urlopen(request, timeout=30) as response, temporary.open('wb') as output:
        expected = response.headers.get('Content-Length')
        headers = {k: response.headers.get(k) for k in ('Content-Length', 'ETag', 'Last-Modified', 'Content-Type')}
        final_url = response.geturl()
        for chunk in iter(lambda: response.read(4 * 1024 * 1024), b''):
            output.write(chunk); size += len(chunk)
            if time.monotonic() - last >= 30:
                print(json.dumps({'event': 'downloading', 'category': category, 'kind': kind, 'bytes': size}), flush=True)
                last = time.monotonic()
        output.flush(); os.fsync(output.fileno())
    if size == 0 or (expected is not None and size != int(expected)):
        raise RuntimeError('Incomplete download: ' + name)
    with gzip.open(temporary, 'rb') as compressed:
        first = compressed.readline()
        if kind == 'metadata':
            json.loads(first)
        elif b'user_id' not in first or b'parent_asin' not in first:
            raise RuntimeError('Unexpected interaction CSV header: ' + name)
        for _ in iter(lambda: compressed.read(4 * 1024 * 1024), b''):
            pass  # Validate the complete gzip CRC before exposing a completed source.
    sha = digest(temporary)
    atomic(proof, {'status': 'PASS', 'category': category, 'kind': kind, 'url': url,
                  'final_url': final_url, 'sha256': sha, 'bytes': size, 'headers': headers,
                  'gzip_integrity_verified': True, 'elapsed_s': time.monotonic() - started,
                  'retrieved_at': datetime.now().astimezone().isoformat(timespec='seconds')})
    temporary.replace(target)
    print(json.dumps({'event': 'complete', 'category': category, 'kind': kind, 'bytes': size, 'sha256': sha}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kind', choices=['interactions', 'metadata', 'all'], default='interactions')
    parser.add_argument('--core', choices=['5core', '0core'], default='5core')
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for category in CATEGORIES:
        for kind in (['interactions', 'metadata'] if args.kind == 'all' else [args.kind]):
            fetch(category, kind, args.core)


if __name__ == '__main__':
    main()
