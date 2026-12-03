#!/usr/bin/env python3
"""Plan, or explicitly execute, cleanup of the completely verified L20 archive.

Default is a read-only plan. --execute removes only the fixed original remote
experiment root, its exact legacy symlink, the resulting empty alias parent,
and an independently archived, exactly recognized 104-byte preflight temporary.
It never signals any process. All verification inputs are required.
"""
import argparse
import base64
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import zlib
from datetime import datetime, timezone


LOCAL_ROOT = Path('/data2/lyq/laya_usersim/laya_usersim')
ARCHIVE_ROOT = LOCAL_ROOT / 'archives/l20_return_20261015/root'
LOCAL_MACHINE_ID = '8c15969851d648b7945db46393f56ebd'
REMOTE_MACHINE_ID = '7c0d67d334144cf6b58d207df5ca9253'
REMOTE_ROOT = '/data2/lyq/laya_sim'
REMOTE_ALIAS = '/data2/lyq/laya_usersim/laya_usersim'
TMP_ROOT = '/tmp/laya_candidate_migration_preflight_ri7p2ydh'


REMOTE_CODE = r'''
import base64,hashlib,json,os,shutil,stat,time,zlib
p=json.loads(zlib.decompress(base64.b64decode(PAYLOAD_VALUE)))
root='/data2/lyq/laya_sim';alias='/data2/lyq/laya_usersim/laya_usersim';tmp='/tmp/laya_candidate_migration_preflight_ri7p2ydh'
if open('/etc/machine-id').read().strip()!='7c0d67d334144cf6b58d207df5ca9253':raise RuntimeError('Wrong remote machine')
manifest=p['manifest']
if manifest['root']!=root:raise RuntimeError('Wrong manifest root')
if os.path.islink(root) or os.path.realpath(root)!=root:raise RuntimeError('Remote root changed type or resolution')
s=os.lstat(root)
if (s.st_dev,s.st_ino)!=(manifest['root_device'],manifest['root_inode']):raise RuntimeError('Remote root identity changed')
if s.st_uid!=os.getuid():raise RuntimeError('Remote root not owned by this account')
if not shutil.rmtree.avoids_symlink_attacks:raise RuntimeError('Safe descriptor-based rmtree unavailable')
live=[]
for pid in os.listdir('/proc'):
    if not pid.isdigit() or int(pid)==os.getpid():continue
    proc='/proc/'+pid
    try:
        if os.stat(proc).st_uid!=os.getuid():continue
        cmd=open(proc+'/cmdline','rb').read().replace(b'\0',b' ').decode(errors='replace')
        cwd=os.readlink(proc+'/cwd')
        if any(r in cmd or cwd==r or cwd.startswith(r+'/') for r in [root,alias]):live.append({'pid':int(pid),'cwd':cwd,'cmdline':cmd[:500]})
    except (OSError,ProcessLookupError):continue
if live:raise RuntimeError('Owned remote processes still reference the experiment: '+json.dumps(live))
def scan():
    rows=[]
    for parent,dirs,files in os.walk(root,followlinks=False):
        dirs.sort();files.sort()
        for name in dirs+files:
            path=os.path.join(parent,name);s=os.lstat(path)
            kind='symlink' if stat.S_ISLNK(s.st_mode) else 'directory' if stat.S_ISDIR(s.st_mode) else 'file' if stat.S_ISREG(s.st_mode) else 'other'
            v={'path':os.path.relpath(path,root),'kind':kind,'size':s.st_size,'mtime_ns':s.st_mtime_ns,'mode':stat.S_IMODE(s.st_mode),'uid':s.st_uid,'gid':s.st_gid,'device':s.st_dev,'inode':s.st_ino,'nlink':s.st_nlink}
            if s.st_uid!=os.getuid():raise RuntimeError('Foreign owner within experiment: '+path)
            if s.st_dev!=manifest['root_device'] or kind=='other':raise RuntimeError('Unexpected filesystem or special file: '+path)
            if kind=='symlink':
                v['target']=os.readlink(path);v['realpath']=os.path.realpath(path)
                if not(v['realpath']==root or v['realpath'].startswith(root+'/')):raise RuntimeError('External symlink: '+path)
            rows.append(v)
    return rows
expected=[{k:v for k,v in x.items() if k!='sha256'} for x in manifest['entries']]
actual=scan()
if actual!=expected:raise RuntimeError('Source tree differs from the complete archived manifest; no deletion performed')
alias_exists=os.path.lexists(alias)
if alias_exists and (not os.path.islink(alias) or os.readlink(alias)!=root):raise RuntimeError('Legacy alias changed; no deletion performed')
tmp_state={'path':tmp,'eligible':False,'reason':'absent','files':{}}
if os.path.lexists(tmp):
    ts=os.lstat(tmp)
    if not stat.S_ISDIR(ts.st_mode) or ts.st_uid!=os.getuid():tmp_state['reason']='unexpected root type or owner'
    elif set(os.listdir(tmp))!={'.rank0.lock','events.rank0.jsonl'}:tmp_state['reason']='unexpected entries'
    else:
        good=True
        for name in ['.rank0.lock','events.rank0.jsonl']:
            path=os.path.join(tmp,name);fs=os.lstat(path)
            if not stat.S_ISREG(fs.st_mode) or fs.st_uid!=os.getuid():good=False;break
            with open(path,'rb')as stream:data=stream.read(1025)
            if len(data)>1024 or fs.st_size!=len(data):good=False;break
            tmp_state['files'][name]={'size':len(data),'sha256':hashlib.sha256(data).hexdigest(),'data_base64':base64.b64encode(data).decode()}
        if good and tmp_state['files'].get('.rank0.lock',{}).get('size')==0 and tmp_state['files'].get('events.rank0.jsonl',{}).get('size')==104:
            tmp_state.update(eligible=True,reason='exact owned two-file migration preflight temporary')
        else:tmp_state['reason']='unexpected file kind, owner, or size'
result={'status':'PASS','mode':'execute' if p['execute'] else 'plan','machine_id':manifest['machine_id'],'remote_root':root,'root_inode':manifest['root_inode'],'source_manifest_sha256':p['source_manifest_sha256'],'archived_regular_bytes':sum(x['size']for x in manifest['entries']if x['kind']=='file'),'archived_files':sum(x['kind']=='file'for x in manifest['entries']),'live_owned_processes':live,'legacy_alias_present':alias_exists,'preflight_temporary':tmp_state,'deleted_paths':[],'time_unix':time.time()}
if p['execute']:
    if p.get('expected_preflight')!=tmp_state:raise RuntimeError('Preflight temporary changed after local archive; no deletion performed')
    shutil.rmtree(root)
    result['deleted_paths'].append(root)
    if alias_exists:
        if not os.path.islink(alias) or os.readlink(alias)!=root:raise RuntimeError('Alias changed after cleanup; protected')
        os.unlink(alias);result['deleted_paths'].append(alias)
    alias_parent=os.path.dirname(alias)
    if os.path.isdir(alias_parent) and not os.path.islink(alias_parent) and not os.listdir(alias_parent):
        os.rmdir(alias_parent);result['deleted_paths'].append(alias_parent)
    if tmp_state['eligible']:
        shutil.rmtree(tmp);result['deleted_paths'].append(tmp)
    result['remote_root_absent']=not os.path.lexists(root)
    result['legacy_alias_absent']=not os.path.lexists(alias)
    result['preflight_temporary_absent']=not os.path.lexists(tmp)
    if not result['remote_root_absent'] or not result['legacy_alias_absent']:raise RuntimeError('Remote cleanup did not finish')
print(json.dumps(result,ensure_ascii=False))
'''


def digest(path):
    h = hashlib.sha256()
    fd = os.open(path, os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0))
    with os.fdopen(fd, 'rb') as stream:
        before = os.fstat(stream.fileno())
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
        after = os.fstat(stream.fileno())
    if (before.st_size, before.st_mtime_ns, before.st_ino) != (after.st_size, after.st_mtime_ns, after.st_ino):
        raise RuntimeError(f'Proof changed while reading: {path}')
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    os.replace(temp, path)


def load_json(path):
    path = Path(path)
    if not path.is_absolute() or path.is_symlink():
        raise RuntimeError(f'Proof must be an absolute ordinary file: {path}')
    return json.loads(path.read_text())


def within(path, parent):
    try:
        Path(path).relative_to(parent)
        return True
    except ValueError:
        return False


def validate_local(a):
    if Path('/etc/machine-id').read_text().strip() != LOCAL_MACHINE_ID:
        raise RuntimeError('Cleanup must run on the original local server')
    manifest = load_json(a.manifest)
    verified = load_json(a.archive_verification)
    stable = load_json(a.stable_receipt)
    msha = digest(a.manifest)
    vsha = digest(a.archive_verification)
    if manifest.get('schema') != 'l20_return_complete_archive_v1' or manifest.get('status') != 'PASS' or manifest.get('machine_id') != REMOTE_MACHINE_ID or manifest.get('root') != REMOTE_ROOT:
        raise RuntimeError('Complete remote archive manifest is not valid')
    if verified.get('schema') != 'l20_return_archive_verification_v1' or verified.get('status') != 'PASS' or verified.get('manifest_sha256') != msha:
        raise RuntimeError('Local archive verification is missing or does not seal this manifest')
    if Path(verified.get('archive_root', '')).resolve() != ARCHIVE_ROOT.resolve() or not ARCHIVE_ROOT.is_dir() or ARCHIVE_ROOT.is_symlink():
        raise RuntimeError('Unexpected archive destination')
    counts = {kind: sum(x['kind'] == kind for x in manifest['entries']) for kind in ['file', 'directory', 'symlink']}
    if verified.get('checked') != counts or verified.get('checked_regular_bytes') != sum(x['size'] for x in manifest['entries'] if x['kind'] == 'file') or verified.get('failures') or verified.get('extra_paths'):
        raise RuntimeError('Archive verification is incomplete')
    if stable.get('status') != 'PASS' or stable.get('stable') is not True or stable.get('local_machine_id') != LOCAL_MACHINE_ID or stable.get('devices') != [3, 6, 7]:
        raise RuntimeError('Three-GPU local training stability has not been verified')
    if stable.get('source_manifest_sha256') != msha or stable.get('archive_verification_sha256') != vsha or Path(stable.get('archive_root', '')).resolve() != ARCHIVE_ROOT.resolve():
        raise RuntimeError('Stability proof does not refer to this archive and verification')
    observed = stable.get('observed_training_updates')
    if not isinstance(observed, int) or isinstance(observed, bool) or observed < 2:
        raise RuntimeError('At least two actual resumed local optimizer updates are required')
    if not isinstance(stable.get('last_loss'), (int, float)) or not math.isfinite(stable['last_loss']):
        raise RuntimeError('Finite actual local training loss is required')
    proofs = stable.get('proof_paths')
    if not isinstance(proofs, dict) or not proofs:
        raise RuntimeError('Pinned actual proof files are required')
    for path, expected in proofs.items():
        if not Path(path).is_absolute() or Path(path).is_symlink() or not Path(path).is_file() or digest(path) != expected:
            raise RuntimeError(f'Pinned training proof is absent or changed: {path}')
    out = Path(stable.get('runtime_output', '')).resolve()
    if not out.is_dir() or not within(out, LOCAL_ROOT / 'runs'):
        raise RuntimeError('Runtime output must be an existing directory in the main project runs')
    pid = stable.get('controller_pid')
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 1:
        raise RuntimeError('Invalid local controller PID')
    script = Path(stable.get('controller_script', ''))
    if not script.is_absolute() or not script.is_file() or not within(script.resolve(), LOCAL_ROOT / 'scripts'):
        raise RuntimeError('Controller script is outside the current project')
    argv = (Path('/proc') / str(pid) / 'cmdline').read_bytes().split(b'\0')
    if str(script).encode() not in argv:
        raise RuntimeError('Local controller PID does not run the verified migration script')
    if Path(os.readlink(f'/proc/{pid}/cwd')).resolve() != LOCAL_ROOT.resolve():
        raise RuntimeError('Local controller working directory is incorrect')
    if os.stat(f'/proc/{pid}').st_uid != os.getuid():
        raise RuntimeError('Local controller is not owned by this account')
    return manifest, msha, vsha, stable


def remote_check(payload):
    packed = base64.b64encode(zlib.compress(json.dumps(payload, separators=(',', ':')).encode(), 6)).decode()
    code = REMOTE_CODE.replace('PAYLOAD_VALUE', repr(packed))
    result = subprocess.run(['ssh', '-o', 'BatchMode=yes', 'laya-l20-lyq', 'python3', '-B', '-'], input=code, text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(f'Remote cleanup stopped safely ({result.returncode}): {result.stderr[-8000:]}')
    return json.loads(result.stdout)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', required=True)
    p.add_argument('--archive-verification', required=True)
    p.add_argument('--stable-receipt', required=True)
    p.add_argument('--receipt', required=True)
    p.add_argument('--execute', action='store_true', help='Actually remove the verified fixed remote paths; default only plans')
    a = p.parse_args()
    receipt_path = Path(a.receipt)
    if not receipt_path.is_absolute() or within(receipt_path.resolve(), ARCHIVE_ROOT.resolve()):
        raise RuntimeError('Cleanup receipt must be outside the frozen archive, at an absolute local path')
    manifest, msha, vsha, stable = validate_local(a)
    payload = {'manifest': manifest, 'source_manifest_sha256': msha, 'execute': False}
    preview = remote_check(payload)
    atomic_json(receipt_path.with_name('remote_cleanup_preview.json'), preview)
    preflight_archive = receipt_path.with_name('preflight_temporary_archive.json')
    atomic_json(preflight_archive, preview['preflight_temporary'])
    if a.execute:
        # Recheck liveness and pinned proof files immediately before the remote action.
        validate_local(a)
        payload.update(execute=True, expected_preflight=preview['preflight_temporary'])
        result = remote_check(payload)
    else:
        result = preview
    result.update(local_receipt_schema='verified_l20_return_cleanup_v1', captured_at=datetime.now(timezone.utc).isoformat(), archive_root=str(ARCHIVE_ROOT), archive_verification_sha256=vsha, stable_receipt_sha256=digest(a.stable_receipt), source_manifest_sha256=msha, preflight_archive=str(preflight_archive), preflight_archive_sha256=digest(preflight_archive))
    atomic_json(receipt_path, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
