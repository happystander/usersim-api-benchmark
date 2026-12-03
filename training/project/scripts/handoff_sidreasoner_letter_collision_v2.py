#!/usr/bin/env python3
"""Safely replace only the invalid LETTER branch while retaining prior results."""
from __future__ import annotations

import argparse
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / name) for name in ('scripts', 'src', 'vendor/decider')]
import run_sidreasoner_letter_collision_v2_campaign as campaign
import handoff_sidreasoner_multi_retriever_transfer as prior_handoff
import handoff_sidreasoner_tiger_prior_c_extension as identity_helper

base = campaign.base


def snapshot_previous(directory, *, sasrec=False, multi=False):
    directory = Path(directory).resolve()
    if not multi:
        return prior_handoff.snapshot_previous(directory, sasrec=sasrec)
    evidence = identity_helper.sealed_markers(directory)
    def pin(path, expected=None):
        actual = base.sha256_file(path)
        base.require(expected is None or actual == expected, 'Completed payload already changed')
        evidence[str(path.relative_to(directory))] = actual
    def checkpoint(path):
        pin(path)
        for name, expected in base.read(path)['files_sha256'].items(): pin(path.parent/name, expected)
    for marker in directory.glob('train/*/*/trials/*/COMPLETE'):
        for cp in marker.parent.glob('checkpoints/epoch_*/COMPLETE'): checkpoint(cp)
    for marker in directory.glob('tokenizers/*/COMPLETE'):
        for cp in marker.parent.glob('checkpoints/epoch_*/COMPLETE'): checkpoint(cp)
    for marker in directory.glob('retrieval/*/*/COMPLETE'):
        selection = marker.parent/'selection.json'
        pin(selection, base.read(marker)['selection_sha256'])
    for marker in directory.glob('native/*/*/*/*/COMPLETE'):
        manifest = marker.parent/'manifest.json';pin(manifest, base.read(marker)['manifest_sha256'])
        for spec in base.read(manifest)['files'].values(): pin(marker.parent/spec['file'], spec['sha256'])
    for marker in directory.glob('labels/*/*/*/*/COMPLETE'):
        manifest = marker.parent/'manifest.json';pin(manifest, base.read(marker)['manifest_sha256'])
        meta=base.read(manifest);pin(marker.parent/meta['labels_file'],meta['labels_sha256'])
    return evidence


def snapshot_stopped_letter_checkpoints(directory):
    directory = Path(directory).resolve(); evidence = {}
    for marker in directory.glob('train/letter/*/trials/*/checkpoints/epoch_*/COMPLETE'):
        evidence[str(marker.relative_to(directory))] = base.sha256_file(marker)
        for name, expected in base.read(marker)['files_sha256'].items():
            path = marker.parent/name
            base.require(base.sha256_file(path) == expected, 'Stopped legacy LETTER checkpoint changed')
            evidence[str(path.relative_to(directory))] = expected
    return evidence


def archive_active_letter_checkpoints(directory, archive_root):
    """Hardlink immutable checkpoint payloads before signalling the old job.

    Active best/latest source paths may normally rotate while other permanent
    results are hashed. Their independent archives preserve the captured state
    without preventing the original trainer's legitimate retention policy.
    """
    directory, archive_root = Path(directory).resolve(), Path(archive_root).resolve()
    evidence = {}
    for attempt in range(3):
        captured = 0
        for marker in sorted(directory.glob('train/letter/*/trials/*/checkpoints/epoch_*/COMPLETE')):
            trial = marker.parent.parent.parent
            if (trial/'COMPLETE').exists(): continue
            target = archive_root / str(time.time_ns()) / marker.parent.relative_to(directory)
            target.mkdir(parents=True, exist_ok=False)
            try:
                seal = base.read(marker)
                base.require(set(seal['files_sha256']) == {'model.pt', 'training_state.pt', 'config.json', 'progress.json'},
                             'Active checkpoint has unexpected payload paths')
                for name in ('COMPLETE', *seal['files_sha256']):
                    os.link(marker.parent/name, target/name)
                for name, expected in seal['files_sha256'].items():
                    base.require(base.sha256_file(target/name) == expected,
                                 'Archived active LETTER checkpoint changed')
                for path in target.iterdir():
                    evidence[str(path.relative_to(archive_root))] = base.sha256_file(path)
                captured += 1
            except FileNotFoundError:
                # The original trainer completed its own normal CP pruning.
                # Retain any incomplete archive for diagnosis and retry.
                continue
        if captured or not list(directory.glob('train/letter/*/trials/*/checkpoints/epoch_*/COMPLETE')):
            break
    return evidence


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', default=str(campaign.DEFAULT_OUT))
    args = parser.parse_args(argv)
    out = Path(args.out).resolve()
    cfg = base.read(out / 'experiment_config.json')
    campaign.verify_config(cfg)
    base.require(cfg['out'] == str(out), 'Handoff output identity changed')
    cpu = base.read(out / 'cpu_validation.json')
    base.require(cpu.get('status') == 'PASS'
                 and cpu.get('config_sha256') == base.sha256_file(out / 'experiment_config.json'),
                 'Frozen CPU validation must pass before queue handoff')
    parent, extension, sasrec, multi = (Path(cfg[name]) for name in ('parent_out', 'extension_out', 'sasrec_out', 'previous_multi_out'))
    roots = (parent, extension, sasrec, multi)
    handoff = out / 'handoff'
    handoff.mkdir(parents=True, exist_ok=True)
    old_entry = ROOT / 'scripts/run_sidreasoner_multi_retriever_transfer.py'
    new_entry = ROOT / 'scripts/run_sidreasoner_letter_collision_v2_campaign.py'
    with (handoff / 'lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        launch = base.read(parent / 'controller_launch.json')
        live = identity_helper.identity(launch['pid'])
        if live and str(new_entry) in live['argv']:
            identity_helper.verify_controller(launch, new_entry)
            base.require(launch.get('repair_config_sha256') == base.sha256_file(out / 'experiment_config.json'),
                         'A controller is already running another multi-retriever configuration')
            print({'status': 'already_running', 'pid': launch['pid']}, flush=True)
            return
        before_path = handoff / 'before.json'
        if before_path.exists():
            before = base.read(before_path)
            base.require(before.get('repair_config_sha256') == base.sha256_file(out / 'experiment_config.json'),
                         'Handoff restart configuration changed')
            launch = before['launch']
        else:
            found = identity_helper.verify_controller(launch, old_entry)
            for root in roots:
                base.require(base.read(root / 'controller_launch.json') == launch,
                             'Prior canonical controller identities differ')
            before = {'status': 'prepared', 'time': base.now(), 'launch': launch, 'identity': found,
                      'multi_config_sha256': base.sha256_file(multi / 'experiment_config.json'),
                      'repair_config_sha256': base.sha256_file(out / 'experiment_config.json'),
                      'permanent_artifacts': {str(root): snapshot_previous(root, sasrec=root == sasrec, multi=root == multi) for root in roots},
                      'active_letter_archives': archive_active_letter_checkpoints(multi, handoff/'active_letter_archives'),
                      'previous_parent_state': base.read(parent / 'status.json')}
            base.atomic_json(before_path, before)
        live = identity_helper.identity(launch['pid'])
        if live and live.get('process_state') != 'Z':
            found = identity_helper.verify_controller(launch, old_entry)
            fd = os.pidfd_open(found['pid'])
            try:
                identity_helper.verify_controller(launch, old_entry)
                signal.pidfd_send_signal(fd, signal.SIGTERM)
            finally:
                os.close(fd)
            start = time.monotonic()
            while True:
                live = identity_helper.identity(found['pid'])
                if live is None or live.get('process_state') == 'Z':
                    break
                base.require(live['start_ticks'] == found['start_ticks'], 'Old process identity changed')
                base.require(time.monotonic() - start < 650, 'Old controller did not checkpoint and stop')
                time.sleep(1)
        for root, evidence in before['permanent_artifacts'].items():
            identity_helper.verify_preserved(root, evidence)
        identity_helper.verify_preserved(handoff/'active_letter_archives', before.get('active_letter_archives', {}))
        stopped_letter = snapshot_stopped_letter_checkpoints(multi)
        base.atomic_json(handoff/'stopped_legacy_letter_checkpoints.json', stopped_letter)
        campaign.verify_config(cfg)
        for index, root in enumerate(roots):
            for name in ('controller_launch.json', 'status.json', 'STOPPED.json', 'FAILED.json'):
                path, archived = root / name, handoff / f'prior{index}_{name}'
                if path.exists() and not archived.exists():
                    archived.write_bytes(path.read_bytes())
                if path.exists() and name in ('STOPPED.json', 'FAILED.json'):
                    path.rename(handoff / f'prior{index}_{name}.archived.{time.time_ns()}')
        command = [str(base.PYTHON), '-B', str(new_entry), '--out', str(out), '--previous-multi-out', str(multi)]
        with (out / 'controller.log').open('a') as handle:
            process = subprocess.Popen(command, cwd=ROOT, env=base.environment(),
                                       stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
        identity = identity_helper.identity(process.pid)
        base.require(identity is not None, 'New controller exited at launch')
        record = {'status': 'started', 'time': base.now(), 'pid': process.pid,
                  'start_ticks': identity['start_ticks'], 'uid': os.getuid(), 'entrypoint': str(new_entry),
                  'out': str(parent), 'extension_out': str(extension), 'transfer_out': str(sasrec), 'multi_out': str(multi), 'letter_collision_v2_out': str(out),
                  'config_sha256': base.sha256_file(parent / 'experiment_config.json'),
                  'extension_config_sha256': base.sha256_file(extension / 'experiment_config.json'),
                  'transfer_config_sha256': base.sha256_file(sasrec / 'experiment_config.json'),
                  'multi_config_sha256': base.sha256_file(multi / 'experiment_config.json'),
                  'repair_config_sha256': base.sha256_file(out / 'experiment_config.json')}
        for root in (*roots, out):
            base.atomic_json(root / 'controller_launch.json', record)
        base.atomic_json(handoff / 'COMPLETE', {'status': 'PASS', 'time': base.now(),
                         'old_controller_pid': before['launch']['pid'], 'new_controller_pid': process.pid,
                         'preserved_permanent_files': sum(len(v) for v in before['permanent_artifacts'].values()),
                         'preserved_stopped_legacy_letter_checkpoint_files': len(stopped_letter),
                         'preserved_pre_stop_active_letter_archive_files': len(before.get('active_letter_archives', {})),
                         'files_sha256': {'before.json': base.sha256_file(before_path),
                             'stopped_legacy_letter_checkpoints.json': base.sha256_file(handoff/'stopped_legacy_letter_checkpoints.json')}})
        print({'status': 'started', 'pid': process.pid, 'out': str(out)}, flush=True)


if __name__ == '__main__':
    main()
