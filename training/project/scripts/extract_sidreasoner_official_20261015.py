#!/usr/bin/env python3
"""Safely extract the author's released evaluation/training identities.

The original archive is preserved. Large synthetic reasoning corpora and
generated token caches are intentionally not unpacked for TIGER reproduction.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path, PurePosixPath
import stat
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for part in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            result.update(part)
    return result.hexdigest()


def selected(name):
    path = PurePosixPath(name)
    parts = set(path.parts)
    if '__MACOSX' in parts or path.name == '.DS_Store':
        return False
    return ((bool(parts & {'train', 'valid', 'validation', 'eval', 'test'}) and path.suffix == '.csv')
            or ('info' in parts and path.suffix == '.txt')
            or path.name.endswith(('.index.json', '.item.json')))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path,
                        default=ROOT / 'data/raw/SIDReasoner_official_20261015/Amazon.zip')
    parser.add_argument('--out', type=Path,
                        default=ROOT / 'data/processed/sidreasoner_official_20261015')
    parser.add_argument('--list-only', action='store_true')
    parser.add_argument('--seal-existing', action='store_true',
                        help='Bind previously CRC-verified range-extracted member bytes to the full archive SHA.')
    args = parser.parse_args(argv)
    archive, out = args.archive.resolve(), args.out.resolve()
    source_path = archive.with_name(archive.name + '.source.json')
    source = json.loads(source_path.read_text())
    assert source['status'] == 'PASS' and source['sha256'] == digest(archive)
    assert source['bytes'] == archive.stat().st_size
    records, seen = [], set()
    with zipfile.ZipFile(archive) as zipped:
        for member in zipped.infolist():
            path = PurePosixPath(member.filename)
            assert not path.is_absolute() and '..' not in path.parts and '\\' not in member.filename
            assert member.filename not in seen, 'Duplicate ZIP member'
            assert not stat.S_ISLNK(member.external_attr >> 16), 'ZIP symlink is not allowed'
            seen.add(member.filename)
            if member.is_dir():
                continue
            records.append({'member': member.filename, 'bytes': member.file_size,
                            'compressed_bytes': member.compress_size, 'crc32': '%08x' % member.CRC,
                            'selected': selected(member.filename)})
        chosen = [record for record in records if record['selected']]
        assert chosen and sum(record['bytes'] for record in chosen) < 20 * 1024 ** 3
        summary = {'archive_entries': len(records), 'archive_uncompressed_bytes': sum(r['bytes'] for r in records),
                   'selected_entries': len(chosen), 'selected_uncompressed_bytes': sum(r['bytes'] for r in chosen),
                   'selected_members': chosen}
        print(json.dumps(summary, indent=2), flush=True)
        if args.list_only:
            return summary
        if args.seal_existing:
            assert out.is_dir() and (out / 'RANGE_PREVIEW_COMPLETE').is_file()
            assert not (out / 'EXTRACTION_COMPLETE').exists(), 'Extraction is already sealed'
        else:
            assert not out.exists(), 'Never overwrite an existing extraction'
            out.mkdir(parents=True)
        for record in chosen:
            target = out.joinpath(*PurePosixPath(record['member']).parts)
            assert target.is_relative_to(out)
            target.parent.mkdir(parents=True, exist_ok=True)
            result, written = hashlib.sha256(), 0
            if args.seal_existing:
                assert target.is_file() and not target.is_symlink()
                with zipped.open(record['member']) as inp:
                    for data in iter(lambda: inp.read(4 * 1024 * 1024), b''):
                        result.update(data)
                        written += len(data)
                assert target.stat().st_size == written and digest(target) == result.hexdigest(), \
                    'Range-extracted bytes differ from the complete author archive'
            else:
                with zipped.open(record['member']) as inp, target.open('xb') as dest:
                    for data in iter(lambda: inp.read(4 * 1024 * 1024), b''):
                        dest.write(data)
                        result.update(data)
                        written += len(data)
            assert written == record['bytes']
            record['sha256'] = result.hexdigest()
            print(json.dumps({'extracted': record['member'], 'bytes': written}), flush=True)
    manifest = {'schema': 'sidreasoner_official_extraction_v1', 'status': 'PASS',
                'created_at': datetime.now(timezone.utc).isoformat(),
                'source_archive': str(archive), 'archive_sha256': source['sha256'],
                'download_source_sha256': digest(source_path), 'original_members': records,
                'files': {record['member']: {'bytes': record['bytes'], 'sha256': record['sha256']}
                          for record in chosen},
                'policy': 'Preserve author train/validation/test CSV, info SID catalog and index/item JSON bytes; '
                          'do not unpack synthetic reasoning/alignment corpora.',
                'source_extractor_sha256': {str(Path(__file__).resolve()): digest(__file__)}}
    (out / 'extraction_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    (out / 'EXTRACTION_COMPLETE').write_text(json.dumps({'status': 'PASS',
         'manifest_sha256': digest(out / 'extraction_manifest.json')}, indent=2) + '\n')
    return manifest


if __name__ == '__main__':
    main()
