"""One lightweight node probe, one nvidia-smi XML call, no workload mutation."""
import datetime
import json
import os
import pwd
import subprocess
from pathlib import Path
import xml.etree.ElementTree as ET


def proc_identity(pid):
    p = Path('/proc') / str(pid)
    out = {'pid': int(pid)}
    try:
        fields = dict(s.split(':', 1) for s in (p / 'status').read_text().splitlines() if ':' in s)
        uid = int(fields['Uid'].split()[0])
        out.update(uid=uid, comm=fields.get('Name', '').strip())
        try: out['owner'] = pwd.getpwuid(uid).pw_name
        except KeyError: out['owner'] = str(uid)
        cmd = (p / 'cmdline').read_bytes().split(b'\0')[0].decode(errors='replace')
        out['executable_basename'] = Path(cmd).name
    except (OSError, ValueError, KeyError):
        out['identity_readable'] = False
    return out


def flat_leaves(node, prefix=''):
    out = {}
    if node is None: return out
    for child in node:
        key = prefix + '/' + child.tag if prefix else child.tag
        if len(child): out.update(flat_leaves(child, key))
        else: out[key] = (child.text or '').strip()
    return out


def probe():
    result = {'at': datetime.datetime.now().astimezone().isoformat(), 'GPU_query_count': 1,
              'processes_changed': False, 'model_imported': False}
    command = subprocess.run(['nvidia-smi', '-q', '-x'], capture_output=True, text=True, timeout=20)
    if command.returncode:
        raise RuntimeError('nvidia-smi failed: ' + (command.stderr or command.stdout).strip()[:600])
    root = ET.fromstring(command.stdout); rows = []
    for gpu in root.findall('gpu'):
        minor = gpu.findtext('minor_number', '').strip()
        if not minor.isdigit(): raise ValueError('Missing physical GPU minor index')
        processes = gpu.find('processes')
        if processes is None: raise ValueError('Missing process visibility')
        record = {'index': int(minor), 'uuid': gpu.findtext('uuid', '').strip(),
          'name': gpu.findtext('product_name'), 'used_memory': gpu.findtext('fb_memory_usage/used'),
          'free_memory': gpu.findtext('fb_memory_usage/free'),
          'gpu_utilization': gpu.findtext('utilization/gpu_util'),
          'ecc_mode': gpu.findtext('ecc_mode/current_ecc'),
          'ecc_fields': flat_leaves(gpu.find('ecc_errors')), 'processes': []}
        for process in processes.findall('process_info'):
            pid = process.findtext('pid', '').strip()
            row = {'pid': int(pid) if pid.isdigit() else None,
                   'type': process.findtext('type', '').strip(),
                   'used_memory': process.findtext('used_memory'),
                   'reported_name_basename': Path(process.findtext('process_name', '')).name}
            if pid.isdigit(): row.update(proc_identity(pid))
            record['processes'].append(row)
        rows.append(record)
    if not rows: raise ValueError('No GPU records')
    if len({r['index'] for r in rows}) != len(rows) or len({r['uuid'] for r in rows}) != len(rows):
        raise ValueError('Duplicate GPU index or UUID')
    if any(not r['uuid'].startswith('GPU-') for r in rows): raise ValueError('Invalid GPU UUID')
    result.update(status='PASS', driver=root.findtext('driver_version'), gpus=rows)
    return result


if __name__ == '__main__':
    try: print(json.dumps(probe(), ensure_ascii=False), flush=True)
    except Exception as error:
        print(json.dumps({'status': 'FAIL', 'error': repr(error), 'GPU_query_count': 1}), flush=True)
        raise SystemExit(1)
