#!/usr/bin/env python3
"""Read-only progress snapshot: no model, label, or prediction file is opened."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import shutil


def process_snapshot(pid, *, proc_root=Path('/proc'), output_directory=None, identity=None):
    """A present PID alone does not establish a live controller or stage."""
    result = {'pid': pid, 'exists': False, 'live': False, 'identity_matches': False}
    if not isinstance(pid, int) or pid <= 0:
        return result
    directory = proc_root / str(pid)
    try:
        stat = (directory / 'stat').read_text()
        fields = stat[stat.rfind(')') + 2:].split()
        state, start_ticks = fields[0], int(fields[19])
        argv = [x.decode(errors='replace') for x in (directory / 'cmdline').read_bytes().split(b'\0') if x]
    except (FileNotFoundError, PermissionError, ProcessLookupError, IndexError, ValueError):
        return result
    result.update(exists=True, state=state, start_ticks=start_ticks)
    matches = True
    if output_directory is not None:
        expected = str(output_directory.resolve())
        matches = ('--out' in argv and argv.index('--out') + 1 < len(argv)
                   and str(Path(argv[argv.index('--out') + 1]).resolve()) == expected
                   and any(Path(x).name in ('run_campaign.py', 'run_campaign_v2.py') for x in argv))
    if identity is not None:
        matches = (matches and identity.get('pid') == pid
                   and identity.get('start_ticks') == start_ticks
                   and identity.get('argv') == argv)
    result['identity_matches'] = matches
    result['live'] = bool(matches and state not in ('Z', 'X', 'x'))
    return result


def snapshot(base, *, proc_root=Path('/proc')):
    base = Path(base)
    result = {'updated_at': datetime.now().astimezone().isoformat(),
              'storage_root': str(base), 'controllers': {}, 'training': {}}
    campaign = base / 'runs/campaign'
    directories = set(campaign.glob('*_execution*'))
    directories.update(base / 'runs' / name / 'execution'
                       for name in ('parent_supplement', 'reranker_controls'))
    for directory in sorted(directories):
        status = directory / 'status.json'
        if not status.exists():
            continue
        d = json.loads(status.read_text())
        name = directory.name if directory.parent == campaign else directory.parent.name + '/' + directory.name
        proc = process_snapshot(d.get('pid'), proc_root=proc_root, output_directory=directory)
        complete_path = next((directory / x for x in ('COMPLETE.json', 'COMPLETE') if (directory / x).exists()), None)
        complete = json.loads(complete_path.read_text()) if complete_path else None
        active = [k for k, s in d['stages'].items() if s['status'] == 'RUNNING']
        item = {
            'status_path': str(status), 'status_updated_at': d.get('updated_at'),
            'counts': d['counts'], 'pid': d.get('pid'), 'controller_process': proc,
            'active': active,
            'active_note': 'Recorded RUNNING stages; live processes are checked separately below.',
            'running_stage_processes': {},
            'failed': {k: s.get('error') for k, s in d['stages'].items() if s['status'] == 'FAIL'},
            'completion_path': str(complete_path) if complete_path else None,
            'completion_status': complete.get('status') if complete else None,
            'current': True,
            'display_state': ('SEALED' if complete_path else
                              ('RUNNING' if active else 'WAITING') if proc['live'] else 'NO_LIVE_CONTROLLER'),
        }
        for key in active:
            attempts = d['stages'][key].get('attempts', [])
            identity = attempts[-1].get('process_identity') if attempts else None
            stage_pid = identity.get('pid') if identity else None
            item['running_stage_processes'][key] = process_snapshot(
                stage_pid, proc_root=proc_root, identity=identity)
        stop = directory / 'STOPPED_FOR_AUDIT_FIX.json'
        replacement = campaign / 'source_native_execution_v2/status.json'
        if name == 'source_native_execution' and stop.exists() and replacement.exists():
            item.update(current=False, display_state='SUPERSEDED',
                        superseded_by=str(replacement), stopped_for_audit_fix=str(stop),
                        superseded_note='Preserved historical CPU preparation failure; current native work is in source_native_execution_v2.')
        result['controllers'][name] = item
    for directory in sorted((base / 'runs/response').glob('*')):
        if not directory.is_dir():
            continue
        events = directory / 'training.jsonl'
        complete = directory / 'COMPLETE'
        item = {'completed': complete.exists()}
        if events.exists():
            records = [json.loads(line) for line in events.read_text().splitlines()]
            item['completed_epochs'] = len(records)
            item['validation_nll_by_epoch'] = [r['validation_mean_task_nll'] for r in records]
            item['seconds_per_epoch'] = [r['elapsed_seconds'] for r in records]
        if complete.exists():
            d = json.loads(complete.read_text())
            item['selected_checkpoint'] = d['best_checkpoint']
            item['best_validation_nll'] = d['best_validation_nll']
        result['training'][directory.name] = item
    result['storage_free_gib'] = {p: round(shutil.disk_usage(p).free / 2**30, 1)
                                  for p in ('/data2', '/data3')}
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base', type=Path, default=Path('/data3/lyq/usersim_baselines_20261022'))
    args = p.parse_args()
    print(json.dumps(snapshot(args.base), ensure_ascii=False, indent=2))
