#!/usr/bin/env python3
"""Safely insert four retrievers into the existing owned GPU queue."""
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
import run_sidreasoner_multi_retriever_transfer as campaign
import handoff_sidreasoner_tiger_prior_c_extension as identity_helper

base = campaign.base


def snapshot_previous(directory, *, sasrec=False):
    """Preserve all permanent results, including special native-cache seals.

    Rotating recovery checkpoints from active RL are intentionally excluded by
    the existing helper. A finished SASRec trial's retained best/latest weights
    are permanent and are explicitly included here.
    """
    directory = Path(directory).resolve()
    evidence = identity_helper.sealed_markers(directory)
    if not sasrec:
        return evidence
    for marker in sorted(directory.glob('retrieval/*/COMPLETE')):
        selection = marker.parent / 'selection.json'
        base.require(base.read(marker).get('selection_sha256') == base.sha256_file(selection),
                     'Previously sealed SASRec model selection changed')
        evidence[str(selection.relative_to(directory))] = base.sha256_file(selection)
    for marker in sorted(directory.glob('sasrec/*/trials/*/COMPLETE')):
        for cp in marker.parent.glob('checkpoints/epoch_*/COMPLETE'):
            payload = base.read(cp)
            evidence[str(cp.relative_to(directory))] = base.sha256_file(cp)
            for name, expected in payload['files_sha256'].items():
                path = cp.parent / name
                base.require(base.sha256_file(path) == expected, 'SASRec checkpoint already changed')
                evidence[str(path.relative_to(directory))] = expected
    for marker in sorted(directory.glob('native/*/*/*/COMPLETE')):
        manifest = marker.parent / 'manifest.json'
        seal, meta = base.read(marker), base.read(manifest)
        base.require(seal.get('manifest_sha256') == base.sha256_file(manifest), 'Native cache already changed')
        evidence[str(manifest.relative_to(directory))] = base.sha256_file(manifest)
        for payload in meta['files'].values():
            path = (marker.parent / payload['file']).resolve()
            base.require(path.is_relative_to(directory) and base.sha256_file(path) == payload['sha256'],
                         'Previously sealed native cache already changed')
            evidence[str(path.relative_to(directory))] = payload['sha256']
    for marker in sorted(directory.glob('labels/*/*/*/COMPLETE')):
        manifest = marker.parent / 'manifest.json'
        seal, meta = base.read(marker), base.read(manifest)
        base.require(seal.get('manifest_sha256') == base.sha256_file(manifest), 'Separate labels already changed')
        evidence[str(manifest.relative_to(directory))] = base.sha256_file(manifest)
        path = (marker.parent / meta['labels_file']).resolve()
        base.require(path.is_relative_to(directory) and base.sha256_file(path) == meta['labels_sha256'],
                     'Previously sealed labels already changed')
        evidence[str(path.relative_to(directory))] = meta['labels_sha256']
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
    parent, extension, sasrec = (Path(cfg[name]) for name in ('parent_out', 'extension_out', 'sasrec_out'))
    roots = (parent, extension, sasrec)
    handoff = out / 'handoff'
    handoff.mkdir(parents=True, exist_ok=True)
    old_entry = ROOT / 'scripts/run_sidreasoner_sasrec_tiger_rl_transfer.py'
    new_entry = ROOT / 'scripts/run_sidreasoner_multi_retriever_transfer.py'
    with (handoff / 'lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        launch = base.read(parent / 'controller_launch.json')
        live = identity_helper.identity(launch['pid'])
        if live and str(new_entry) in live['argv']:
            identity_helper.verify_controller(launch, new_entry)
            base.require(launch.get('multi_config_sha256') == base.sha256_file(out / 'experiment_config.json'),
                         'A controller is already running another multi-retriever configuration')
            print({'status': 'already_running', 'pid': launch['pid']}, flush=True)
            return
        before_path = handoff / 'before.json'
        if before_path.exists():
            before = base.read(before_path)
            base.require(before.get('multi_config_sha256') == base.sha256_file(out / 'experiment_config.json'),
                         'Handoff restart configuration changed')
            launch = before['launch']
        else:
            found = identity_helper.verify_controller(launch, old_entry)
            for root in roots:
                base.require(base.read(root / 'controller_launch.json') == launch,
                             'Prior canonical controller identities differ')
            before = {'status': 'prepared', 'time': base.now(), 'launch': launch, 'identity': found,
                      'multi_config_sha256': base.sha256_file(out / 'experiment_config.json'),
                      'permanent_artifacts': {str(root): snapshot_previous(root, sasrec=root == sasrec) for root in roots},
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
        campaign.verify_config(cfg)
        for index, root in enumerate(roots):
            for name in ('controller_launch.json', 'status.json', 'STOPPED.json', 'FAILED.json'):
                path, archived = root / name, handoff / f'prior{index}_{name}'
                if path.exists() and not archived.exists():
                    archived.write_bytes(path.read_bytes())
                if path.exists() and name in ('STOPPED.json', 'FAILED.json'):
                    path.rename(handoff / f'prior{index}_{name}.archived.{time.time_ns()}')
        command = [str(base.PYTHON), '-B', str(new_entry), '--out', str(out), '--sasrec-out', str(sasrec)]
        with (out / 'controller.log').open('a') as handle:
            process = subprocess.Popen(command, cwd=ROOT, env=base.environment(),
                                       stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
        identity = identity_helper.identity(process.pid)
        base.require(identity is not None, 'New controller exited at launch')
        record = {'status': 'started', 'time': base.now(), 'pid': process.pid,
                  'start_ticks': identity['start_ticks'], 'uid': os.getuid(), 'entrypoint': str(new_entry),
                  'out': str(parent), 'extension_out': str(extension), 'transfer_out': str(sasrec), 'multi_out': str(out),
                  'config_sha256': base.sha256_file(parent / 'experiment_config.json'),
                  'extension_config_sha256': base.sha256_file(extension / 'experiment_config.json'),
                  'transfer_config_sha256': base.sha256_file(sasrec / 'experiment_config.json'),
                  'multi_config_sha256': base.sha256_file(out / 'experiment_config.json')}
        for root in (*roots, out):
            base.atomic_json(root / 'controller_launch.json', record)
        base.atomic_json(handoff / 'COMPLETE', {'status': 'PASS', 'time': base.now(),
                         'old_controller_pid': before['launch']['pid'], 'new_controller_pid': process.pid,
                         'preserved_permanent_files': sum(len(v) for v in before['permanent_artifacts'].values()),
                         'files_sha256': {'before.json': base.sha256_file(before_path)}})
        print({'status': 'started', 'pid': process.pid, 'out': str(out)}, flush=True)


if __name__ == '__main__':
    main()
