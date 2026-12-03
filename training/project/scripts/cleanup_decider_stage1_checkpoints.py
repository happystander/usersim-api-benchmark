#!/usr/bin/env python3
"""Apply the user's stage-1 policy: retain one complete checkpoint per epoch."""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/decider_stage1_checkpoint_cleanup_20260928'
PREFIX = 'runs/decider2b_v8_lora_kuaisar_balanced100k_mmlu10k_8k_'
V1 = PREFIX + 'gpu0_7_v1'
V2 = PREFIX + 'gpu0_7_v2_uniform'
V3 = PREFIX + 'gpu0_7_v3_balancedval'
V4 = PREFIX + 'gpu0_5_6_7_v4_balancedval'
SMOKE = 'runs/decider2b_v8_lora_smoke_gpu0_7_v3'
STAGE2 = ROOT / 'runs/decider2b_v8_lora_movielens32m_enriched_stage2_10k_gpu0_5_6_7_v1'
READY = ROOT / 'results/decider_movielens_stage2_launch_ready.json'
KEEP = {1: V3 + '/checkpoints/step_00003438',
        2: V4 + '/checkpoints/step_00006876',
        3: V4 + '/checkpoints/step_00010314'}
REMOVE = [
    V1 + '/checkpoints/step_00000000',
    V2 + '/checkpoints/step_00000000', V2 + '/checkpoints/step_00000017',
    V3 + '/baseline_checkpoints/step_00000000',
    V3 + '/checkpoints/step_00003554', V3 + '/checkpoints/step_00003621',
    V4 + '/checkpoints/step_00011078', V4 + '/checkpoints/step_00011635',
    SMOKE + '/checkpoints/step_00000000', SMOKE + '/checkpoints/step_00000002',
    SMOKE + '/checkpoints/step_00000003',
    'runs/decider_ood_ratings_20260926/checkpoint_archive/step_00000017',
    'runs/decider_ood_ratings_20260926/checkpoint_archive/step_00003438',
    'runs/decider_ood_ratings_20260926/checkpoint_archive/step_00003506',
    'runs/decider_ood_ratings_20260926/checkpoint_archive/step_00003554',
    'runs/decider_ood_ratings_step11078_20260928/checkpoint_archive/step_00011078',
]


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def inventory(directory):
    files = []
    for p in sorted(directory.rglob('*')):
        s = p.lstat()
        if stat.S_ISLNK(s.st_mode):
            files.append({'name': str(p.relative_to(directory)), 'symlink': os.readlink(p)})
        elif stat.S_ISREG(s.st_mode):
            files.append({'name': str(p.relative_to(directory)), 'bytes': s.st_size,
                          'allocated_bytes': s.st_blocks * 512, 'inode': s.st_ino,
                          'device': s.st_dev, 'nlink': s.st_nlink, 'sha256': sha(p)})
    return files


def check_frozen(proof):
    for name, expected in proof['frozen_files_sha256'].items():
        assert sha(ROOT / name) == expected, name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    os.chdir(ROOT)
    assert not (OUT / 'COMPLETE').exists(), 'This one-time cleanup already completed'
    proof = json.loads(READY.read_text())
    check_frozen(proof)
    frozen = [ROOT / p for p in proof['frozen_files_sha256']]
    retained = []
    for epoch, name in KEEP.items():
        p = ROOT / name
        assert p.is_dir() and not p.is_symlink() and (p / 'COMPLETE').is_file()
        progress = json.loads((p / 'progress.json').read_text())
        assert progress['epoch'] == epoch and progress['next_batch'] == 0
        assert progress['epoch_endpoint'] and progress['questions_seen'] == 110000 * epoch
        assert progress['update'] == 3438 * epoch
        assert (p / 'trainer_state.pt').is_file()
        retained.append({'epoch': epoch, 'path': name, 'progress': progress, 'files': inventory(p)})
    assert sha(ROOT / KEEP[1] / 'adapter_model.safetensors') == sha(
        ROOT / 'runs/decider_ood_ratings_20260926/checkpoint_archive/step_00003438/adapter_model.safetensors')
    assert sha(ROOT / KEEP[2] / 'adapter_model.safetensors') == sha(
        ROOT / 'data/models/decider_kuaisar_epoch2_step6876_adapter/adapter_model.safetensors')
    removed = []
    for name in REMOVE:
        p = ROOT / name
        assert p.is_dir() and not p.is_symlink() and p.resolve() == p
        assert (p / 'COMPLETE').is_file(), name
        assert not any(f == p or p in f.parents for f in frozen), name
        assert not (p == STAGE2 or STAGE2 in p.parents)
        assert not any((ROOT / k) == p or p in (ROOT / k).parents for k in KEEP.values())
        files = inventory(p)
        removed.append({'path': name, 'progress': json.loads((p / 'progress.json').read_text()), 'files': files})
    # No target may be open or memory-mapped by any live process.
    candidates = [str(ROOT / n) + '/' for n in REMOVE]
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit():
            continue
        try:
            for fd in (proc / 'fd').iterdir():
                try:
                    target = os.readlink(fd)
                except OSError:
                    continue
                assert not any(target.startswith(c) for c in candidates), (proc, target)
            maps = (proc / 'maps').read_text()
            assert not any(c in maps for c in candidates), proc
        except (PermissionError, FileNotFoundError, ProcessLookupError):
            continue
    # Preserve all non-checkpoint evidence in affected runs byte-for-byte.
    evidence = {}
    affected = [V1, V2, V3, V4, SMOKE, 'runs/decider_ood_ratings_20260926',
                'runs/decider_ood_ratings_step11078_20260928', 'runs/decider_general_benchmarks_step3506_20260926']
    for name in affected:
        for p in sorted((ROOT / name).rglob('*')):
            rel = p.relative_to(ROOT)
            if any(x in rel.parts for x in ('checkpoints', 'checkpoint_archive', 'baseline_checkpoints')):
                continue
            if p.name in ('latest_checkpoint.txt', 'best_checkpoint.txt', 'checkpoint_retention.json'):
                continue
            if p.is_file() and not p.is_symlink():
                evidence[str(rel)] = sha(p)
    pointers = []
    for name, latest in [(V1, None), (V2, None), (V3, KEEP[1]), (V4, KEEP[3]), (SMOKE, None)]:
        for which in ('latest_checkpoint.txt', 'best_checkpoint.txt'):
            p = ROOT / name / which
            if p.exists():
                before = p.read_text()
                after = (str(ROOT / latest) + '\n') if latest and which == 'latest_checkpoint.txt' else before if latest else None
                if before != after:
                    pointers.append({'path': str(p.relative_to(ROOT)), 'before': before, 'after': after})
    blocks = {}
    for entry in removed:
        for f in entry['files']:
            if 'sha256' in f:
                assert f['nlink'] == 1, 'Unexpected hard link requires separate accounting'
                blocks[(f['device'], f['inode'])] = f['allocated_bytes']
    plan = {'status': 'PREPARED', 'time': datetime.now().astimezone().isoformat(),
            'authorization': 'User: stage 1 每1 epoch留一个checkpoint，清理不要的内容',
            'retained': retained, 'remove': removed, 'pointer_changes': pointers,
            'protected_evidence_sha256': evidence, 'frozen_files_sha256': proof['frozen_files_sha256'],
            'allocated_bytes_to_release': sum(blocks.values()),
            'historical_stopped_markers_preserved': True,
            'stage2_policy_unchanged': True}
    write_json(OUT / 'plan.json', plan)
    print(json.dumps({'mode': 'apply' if args.apply else 'dry_run', 'retained_epochs': list(KEEP),
                      'remove_directories': len(removed), 'release_GiB': sum(blocks.values()) / 2**30,
                      'protected_evidence_files': len(evidence)}, ensure_ascii=False), flush=True)
    if not args.apply:
        return
    # Save small configuration/progress metadata before removing model/optimizer payloads.
    for i, entry in enumerate(removed):
        p = ROOT / entry['path']
        backup = OUT / 'removed_metadata' / f'{i:02d}_{p.parent.parent.name}_{p.name}'
        backup.mkdir(parents=True, exist_ok=True)
        for f in p.iterdir():
            if f.is_file() and not f.is_symlink() and f.stat().st_size < 1048576:
                shutil.copy2(f, backup / f.name)
        assert inventory(p) == entry['files'], 'Checkpoint changed since inventory'
    for change in pointers:
        p = ROOT / change['path']
        assert p.read_text() == change['before']
        if change['after'] is None:
            p.unlink()
        else:
            tmp = p.with_suffix('.tmp')
            tmp.write_text(change['after'])
            tmp.replace(p)
    journal = OUT / 'deletions.jsonl'
    for entry in removed:
        p = ROOT / entry['path']
        shutil.rmtree(p)
        with journal.open('a') as f:
            f.write(json.dumps({'removed': entry['path'], 'time': datetime.now().astimezone().isoformat()}) + '\n')
    for entry in retained:
        assert inventory(ROOT / entry['path']) == entry['files'], entry['path']
    for name, expected in evidence.items():
        assert sha(ROOT / name) == expected, name
    check_frozen(proof)
    for change in pointers:
        p = ROOT / change['path']
        assert (not p.exists()) if change['after'] is None else p.read_text() == change['after']
    for name in affected:
        write_json(ROOT / name / 'checkpoint_retention.json', {
            'policy': 'one complete stage-1 checkpoint per epoch; historical evaluation evidence retained',
            'cleanup_report': str(OUT), 'retained_in_this_run': [p for p in KEEP.values() if p.startswith(name + '/')],
            'removed_in_this_run': [p for p in REMOVE if p.startswith(name + '/')],
            'historical_STOPPED_checkpoint_may_be_pruned': True,
            'resume_requires_explicit_choice_of_retained_checkpoint': True})
    write_json(OUT / 'result.json', {'status': 'PASS', 'time': datetime.now().astimezone().isoformat(),
               'removed_directories': len(removed), 'allocated_file_bytes_released': sum(blocks.values()),
               'retained_epochs': KEEP, 'protected_evidence_files': len(evidence),
               'retained_checkpoint_files_unchanged': True, 'stage2_frozen_checks_passed': True})
    (OUT / 'COMPLETE').write_text('PASS\n')
    print('Cleanup complete; retained checkpoints, evidence and stage-2 dependencies verified.', flush=True)


if __name__ == '__main__':
    main()
