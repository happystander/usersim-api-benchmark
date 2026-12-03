#!/usr/bin/env python3
"""Seal all remote experiment bytes, then verify their local archive.

Only reads remote files. Capture must run after the owner stops experiment writers.
No symlink is traversed; no remote command, transfer, stop, or deletion is performed.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
import time


REMOTE_CODE = r'''
import hashlib,json,os,socket,stat,time
root=ROOT_VALUE
expected_machine=MACHINE_VALUE
machine=open('/etc/machine-id').read().strip()
if machine != expected_machine:raise RuntimeError('Remote machine identity mismatch')
if os.path.islink(root) or os.path.realpath(root)!=root:raise RuntimeError('Remote root must be the original ordinary directory')
root_stat=os.lstat(root)
def scan():
    result=[]
    for parent,dirs,files in os.walk(root,followlinks=False):
        dirs.sort();files.sort()
        for name in dirs+files:
            path=os.path.join(parent,name);s=os.lstat(path)
            kind='symlink' if stat.S_ISLNK(s.st_mode) else 'directory' if stat.S_ISDIR(s.st_mode) else 'file' if stat.S_ISREG(s.st_mode) else 'other'
            item={'path':os.path.relpath(path,root),'kind':kind,'size':s.st_size,'mtime_ns':s.st_mtime_ns,'mode':stat.S_IMODE(s.st_mode),'uid':s.st_uid,'gid':s.st_gid,'device':s.st_dev,'inode':s.st_ino,'nlink':s.st_nlink}
            if kind=='symlink':
                item['target']=os.readlink(path);item['realpath']=os.path.realpath(path)
                if not (item['realpath']==root or item['realpath'].startswith(root+'/')):raise RuntimeError('External symlink: '+path)
            if kind=='other':raise RuntimeError('Special file: '+path)
            if s.st_dev!=root_stat.st_dev:raise RuntimeError('Nested filesystem: '+path)
            result.append(item)
    return result
start=time.time();before=scan();records=[]
for item in before:
    record=dict(item)
    if item['kind']=='file':
        path=os.path.join(root,item['path']);h=hashlib.sha256()
        flags=os.O_RDONLY | getattr(os,'O_NOFOLLOW',0)
        fd=os.open(path,flags)
        with os.fdopen(fd,'rb') as stream:
            a=os.fstat(stream.fileno())
            if (a.st_size,a.st_mtime_ns,a.st_ino)!=(item['size'],item['mtime_ns'],item['inode']):raise RuntimeError('Changed before hash: '+path)
            for block in iter(lambda:stream.read(8*1024*1024),b''):h.update(block)
            b=os.fstat(stream.fileno())
        if (a.st_size,a.st_mtime_ns,a.st_ino)!=(b.st_size,b.st_mtime_ns,b.st_ino):raise RuntimeError('Changed during hash: '+path)
        record['sha256']=h.hexdigest()
    records.append(record)
after=scan()
if before!=after:raise RuntimeError('Remote tree changed during capture; stop all writers and recapture')
print(json.dumps({'schema':'l20_return_complete_archive_v1','status':'PASS','captured_unix':time.time(),'hash_seconds':time.time()-start,'machine_id':machine,'boot_id':open('/proc/sys/kernel/random/boot_id').read().strip(),'hostname':socket.gethostname(),'root':root,'root_device':root_stat.st_dev,'root_inode':root_stat.st_ino,'entries':records},ensure_ascii=False))
'''


def digest(path):
    h = hashlib.sha256()
    fd = os.open(path, os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0))
    with os.fdopen(fd, 'rb') as stream:
        a = os.fstat(stream.fileno())
        if not stat.S_ISREG(a.st_mode):
            raise RuntimeError(f'Not a regular file: {path}')
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
        b = os.fstat(stream.fileno())
    if (a.st_size, a.st_mtime_ns, a.st_ino) != (b.st_size, b.st_mtime_ns, b.st_ino):
        raise RuntimeError(f'Local file changed while hashing: {path}')
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    os.replace(temporary, path)


def capture(a):
    code = REMOTE_CODE.replace('ROOT_VALUE', repr(a.remote_root)).replace('MACHINE_VALUE', repr(a.machine_id))
    result = subprocess.run(['ssh', '-o', 'BatchMode=yes', a.host, 'python3', '-B', '-'], input=code, text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(f'Remote capture failed ({result.returncode}): {result.stderr[-6000:]}')
    value = json.loads(result.stdout)
    value['captured_at'] = datetime.now(timezone.utc).isoformat()
    atomic_json(a.manifest, value)
    summary = {'status': value['status'], 'manifest': a.manifest, 'manifest_sha256': digest(a.manifest), 'counts': dict(Counter(x['kind'] for x in value['entries'])), 'regular_bytes': sum(x['size'] for x in value['entries'] if x['kind'] == 'file'), 'hash_seconds': value['hash_seconds'], 'machine_id': value['machine_id'], 'root': value['root']}
    atomic_json(Path(a.manifest).with_name('capture_receipt.json'), summary)
    print(json.dumps(summary, indent=2))


def verify(a):
    started = time.time()
    value = json.loads(Path(a.manifest).read_text())
    if value.get('schema') != 'l20_return_complete_archive_v1' or value.get('status') != 'PASS':
        raise RuntimeError('A valid completed capture is required')
    root = Path(a.archive_root)
    if root.is_symlink() or not root.is_dir():
        raise RuntimeError('Archive root must be an ordinary directory')
    failures = []
    names = set()
    checked = Counter()
    checked_bytes = 0
    for entry in value['entries']:
        name = entry['path']
        if os.path.isabs(name) or '..' in Path(name).parts:
            raise RuntimeError(f'Unsafe manifest path: {name}')
        names.add(name)
        target = root / name
        try:
            s = os.lstat(target)
            kind = 'symlink' if stat.S_ISLNK(s.st_mode) else 'directory' if stat.S_ISDIR(s.st_mode) else 'file' if stat.S_ISREG(s.st_mode) else 'other'
            if kind != entry['kind']:
                raise RuntimeError(f'Kind mismatch {kind} versus {entry["kind"]}')
            if kind == 'symlink' and os.readlink(target) != entry['target']:
                raise RuntimeError('Literal symlink target mismatch')
            if kind == 'file':
                if s.st_size != entry['size']:
                    raise RuntimeError(f'Size mismatch {s.st_size} versus {entry["size"]}')
                if digest(target) != entry['sha256']:
                    raise RuntimeError('SHA256 mismatch')
                checked_bytes += entry['size']
            checked[kind] += 1
        except (OSError, RuntimeError) as e:
            failures.append({'path': name, 'error': str(e)})
    extras = []
    for parent, dirs, files in os.walk(root, followlinks=False):
        for name in dirs + files:
            relative = os.path.relpath(os.path.join(parent, name), root)
            if relative not in names:
                extras.append(relative)
    receipt = {'schema': 'l20_return_archive_verification_v1', 'status': 'PASS' if not failures and not extras else 'FAIL', 'verified_at': datetime.now(timezone.utc).isoformat(), 'manifest': str(Path(a.manifest).resolve()), 'manifest_sha256': digest(a.manifest), 'archive_root': str(root.resolve()), 'checked': dict(checked), 'checked_regular_bytes': checked_bytes, 'seconds': time.time() - started, 'failures': failures, 'extra_paths': extras}
    atomic_json(a.receipt, receipt)
    print(json.dumps(receipt, indent=2))
    if receipt['status'] != 'PASS':
        raise SystemExit(1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='action', required=True)
    c = sub.add_parser('capture')
    c.add_argument('--host', default='laya-l20-lyq')
    c.add_argument('--remote-root', default='/data2/lyq/laya_sim')
    c.add_argument('--machine-id', default='7c0d67d334144cf6b58d207df5ca9253')
    c.add_argument('--manifest', required=True)
    v = sub.add_parser('verify')
    v.add_argument('--manifest', required=True)
    v.add_argument('--archive-root', required=True)
    v.add_argument('--receipt', required=True)
    a = p.parse_args()
    if a.action == 'capture':
        capture(a)
    else:
        verify(a)


if __name__ == '__main__':
    main()
