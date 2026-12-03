#!/usr/bin/env python3
"""Read-only remote inventory and local comparison before returning an experiment.

Does not follow symlinks, mutate the remote host, transfer files, or remove files.
JSON evidence is written only beneath the explicitly supplied local output path.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
from datetime import datetime, timezone


REMOTE_CODE = r'''
import os, stat, json, socket, subprocess
root = ROOT_VALUE
rootdev = os.lstat(root).st_dev
entries=[]; foreign_devices=[]; errors=[]
for parent, dirs, files in os.walk(root, followlinks=False):
    dirs.sort(); files.sort()
    for name in dirs + files:
        path=os.path.join(parent,name)
        try:
            s=os.lstat(path)
            kind='symlink' if stat.S_ISLNK(s.st_mode) else 'directory' if stat.S_ISDIR(s.st_mode) else 'file' if stat.S_ISREG(s.st_mode) else 'other'
            item={'path':os.path.relpath(path,root),'kind':kind,'size':s.st_size,'mtime_ns':s.st_mtime_ns,'uid':s.st_uid,'gid':s.st_gid,'mode':stat.S_IMODE(s.st_mode),'device':s.st_dev,'inode':s.st_ino,'nlink':s.st_nlink}
            if kind=='symlink':
                item.update(target=os.readlink(path),realpath=os.path.realpath(path))
            if s.st_dev!=rootdev:foreign_devices.append(item)
            entries.append(item)
        except OSError as e:errors.append({'path':path,'error':str(e)})
print(json.dumps({'root':root,'root_realpath':os.path.realpath(root),'root_device':rootdev,'hostname':socket.gethostname(),'boot_id':open('/proc/sys/kernel/random/boot_id').read().strip(),'machine_id':open('/etc/machine-id').read().strip(),'ips':subprocess.check_output(['hostname','-I'],text=True).strip(),'foreign_devices':foreign_devices,'errors':errors,'entries':entries},ensure_ascii=False))
'''


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    os.replace(temporary, path)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--host', default='laya-l20-lyq')
    p.add_argument('--remote-root', default='/data2/lyq/laya_sim')
    p.add_argument('--local-root', default='/data2/lyq/laya_usersim/laya_usersim')
    p.add_argument('--output', required=True)
    a = p.parse_args()
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    source = REMOTE_CODE.replace('ROOT_VALUE', repr(a.remote_root))
    remote = subprocess.run(['ssh', '-o', 'BatchMode=yes', a.host, 'python3', '-'], input=source, text=True, capture_output=True, check=True)
    inventory = json.loads(remote.stdout)
    inventory['captured_at'] = datetime.now(timezone.utc).isoformat()
    atomic_json(out / 'remote_metadata.json', inventory)
    counts = {}; statuses = {}; missing = []; different = []; links = []; specials = []; hash_local = []
    runtime_roots = {'.venv-decider', '.tools', '.pytest_cache'}
    for entry in inventory['entries']:
        name = entry['path']; top = name.split('/')[0]
        item = counts.setdefault(top, {'files': 0, 'bytes': 0, 'symlinks': 0, 'directories': 0})
        kind = entry['kind']
        if kind == 'directory':
            item['directories'] += 1
            continue
        if kind == 'symlink':
            item['symlinks'] += 1
            links.append(entry)
        elif kind == 'file':
            item['files'] += 1
            item['bytes'] += entry['size']
        else:
            specials.append(entry)
            continue
        if top in runtime_roots or '__pycache__' in Path(name).parts:
            continue
        local = Path(a.local_root) / name
        if not os.path.lexists(local):
            status = 'missing'
            missing.append(name)
        elif kind == 'symlink':
            if local.is_symlink() and os.readlink(local) == entry['target']:
                status = 'same_symlink'
            else:
                status = 'symlink_conflict'
                different.append({**entry, 'reason': status})
        elif not local.is_file():
            status = 'type_conflict'
            different.append({**entry, 'reason': status})
        elif local.stat().st_size != entry['size']:
            status = 'size_differs'
            different.append({**entry, 'reason': status, 'local_size': local.stat().st_size})
        else:
            status = 'same_size_unverified'
            if top in {'scripts', 'src', 'tests', 'configs', 'docs'}:
                hash_local.append({'path': name, 'sha256': sha256(local)})
        statuses[status] = statuses.get(status, 0) + 1
    summary = {'captured_at': inventory['captured_at'], 'host': a.host, 'remote_root': a.remote_root, 'local_root': a.local_root, 'counts': counts, 'comparison': statuses, 'remote_errors': inventory['errors'], 'foreign_devices': inventory['foreign_devices'], 'external_symlinks': [x for x in links if not (x['realpath'] == a.remote_root or x['realpath'].startswith(a.remote_root + '/'))], 'special_files': specials, 'remote_regular_file_bytes': sum(x['bytes'] for x in counts.values()), 'remote_metadata_sha256': sha256(out / 'remote_metadata.json')}
    atomic_json(out / 'summary.json', summary)
    atomic_json(out / 'different_or_conflicting.json', different)
    atomic_json(out / 'symlinks.json', links)
    atomic_json(out / 'local_source_sha256.json', hash_local)
    (out / 'missing.files-from').write_text(''.join(x + '\n' for x in missing))
    (out / 'all_project.files-from').write_text(''.join(x['path'] + '\n' for x in inventory['entries'] if x['kind'] in {'file', 'symlink'} and x['path'].split('/')[0] not in runtime_roots and '__pycache__' not in Path(x['path']).parts))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
