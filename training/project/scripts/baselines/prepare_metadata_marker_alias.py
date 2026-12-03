#!/usr/bin/env python3
"""Registered byte-preserving JSON alias for one legacy metadata marker.

No verifier, recipe, training/evaluation process or scientific result is changed.
The original regular inode is archived before an atomic, relative symlink swap.
The existing verifier then resolves the exact same 179 bytes to a .json leaf.
"""
from __future__ import annotations
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import stat

ROOT=Path(__file__).resolve().parents[2]
BASE=Path('/data3/lyq/usersim_baselines_20261022')
OUT=BASE/'runs/metadata_marker_alias_20261023'
SCHEMA='usersim_single_metadata_marker_json_alias_v1'
MARKER_SHA='78d32177a241cf7e0755207894183a86f26f85f9f86a15b7f70105566111a664'
AUDIT_SHA='cba7a569d19bb07fc00819566a269cd9882c24ecda444f4cb9868abcff0a66f7'
MANIFEST_SHA='d05d865f5c08ed00467cd6cf4d0af2878e62433184815b36ab33c4a87c782d4b'
MARKER_BYTES=179
FROZEN=('finalize_baseline_stories.py','finalize_baseline_stories_v2.py',
 'compose_baseline_scientific_results_v2.py','finalize_baseline_scope_extensions.py','prepare_ce_control_campaign_v4.py')


def require(ok,message):
    if not ok:raise ValueError(message)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()


def read(path):return json.loads(Path(path).read_text())


def sync_directory(path):
    fd=os.open(Path(path),os.O_RDONLY|os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)


def stable(path,obj):
    path=Path(path);data=(json.dumps(obj,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
    if path.exists():require(path.read_bytes()==data,'Immutable compatibility artifact changed');return
    path.parent.mkdir(parents=True,exist_ok=True);temporary=path.with_name(path.name+'.tmp')
    require(not os.path.lexists(temporary),'Untracked compatibility transaction temporary exists')
    with temporary.open('xb') as f:f.write(data);f.flush();os.fsync(f.fileno())
    os.replace(temporary,path);sync_directory(path.parent)


def source_identity():
    paths=[Path(__file__),*[ROOT/'scripts/baselines'/p for p in FROZEN]]
    return {str(p.resolve()):sha(p) for p in paths}


def paths(base,out):
    base,out=Path(base).resolve(),Path(out).resolve()
    require(out.is_relative_to(base),'Compatibility receipts must remain under data3')
    audits=base/'runs/audits'
    return dict(base=str(base),out=str(out),original=str(audits/'independent_isolation.COMPLETE'),
        target=str(audits/'independent_isolation_COMPLETE.json'),archive=str(out/'original_marker_regular.json'),
        audit=str(audits/'independent_isolation.json'),manifest=str(base/'runs/data/manifest.json'),
        primary=str(base/'runs/finalization/COMPLETE.json'))


def regular(path):
    return stat.S_ISREG(Path(path).lstat().st_mode)


def identity(path):
    p=Path(path);s=p.lstat()
    return dict(device=s.st_dev,inode=s.st_ino,mode=stat.S_IMODE(s.st_mode),bytes=s.st_size,sha256=sha(p))


def verify_small_metadata(p,marker_override=None):
    original=Path(p['original']);marker_path=Path(marker_override or original)
    target=Path(p['target'])
    require(original.parent.resolve().is_relative_to(Path(p['base'])) and target.parent.resolve()==original.parent.resolve(),
        'Marker directory escapes the registered data root')
    if original.is_symlink():
        require(os.readlink(original)==target.name and not target.is_symlink() and original.resolve()==target.resolve(),
            'Refuse to read an unexpected alias target')
    else:require(regular(original),'Original marker is not a regular file')
    require(marker_path.is_file() and sha(marker_path)==MARKER_SHA and marker_path.stat().st_size==MARKER_BYTES,'Known marker bytes changed')
    marker=read(marker_path);audit=read(p['audit'])
    require(marker==dict(sha256=AUDIT_SHA,parent_manifest_sha256=MANIFEST_SHA) and sha(p['audit'])==AUDIT_SHA and
        sha(p['manifest'])==MANIFEST_SHA and audit['schema']=='usersim_baseline_independent_isolation_audit_v1' and audit['status']=='PASS' and
        audit['parent_manifest_sha256']==MANIFEST_SHA,'Marker is not bound to the original PASS audit and parent manifest')
    primary=read(p['primary'])
    require(primary['schema']=='usersim_baseline_finalization_v1' and primary['status']=='PASS' and
        primary['evidence_sha256'][str(original)]==MARKER_SHA,'Primary finalization does not predeclare the exact legacy marker')
    return {p[k]:sha(p[k]) for k in ('audit','manifest','primary')}


def preserved_metadata(base):
    base=Path(base);files=[]
    for name in ('final_stories_v2','scientific_results_v2','baseline_scope_extensions_20261023/finalization'):
        files.extend(base/'runs'/name/leaf for leaf in ('recipe.json','PREPARED.json'))
    files.extend(base/'runs/campaign'/name for name in ('joint_ce_control_plan_v4.json','joint_ce_control_plan_v4.COMPLETE.json'))
    return {str(p):sha(p) for p in files}


def make_plan(base=BASE,out=OUT):
    p=paths(base,out);original=Path(p['original'])
    require(not original.is_symlink() and regular(original),'Fresh compatibility plan requires the original regular marker')
    evidence=verify_small_metadata(p)
    require(not os.path.lexists(p['target']) and not os.path.lexists(p['archive']),'Refuse to adopt unregistered pre-existing target/archive')
    return dict(schema=SCHEMA+'_plan',status='REGISTERED_NOT_APPLIED',paths=p,before=identity(original),
        source_sha256=source_identity(),evidence_sha256=evidence,preserved_metadata_sha256=preserved_metadata(base),relative_link_target=Path(p['target']).name,
        operation='archive original regular inode; create exact same-byte JSON leaf; atomic relative-symlink replace',
        scope='One preregistered 179-byte metadata marker only; no verifier/runtime injection or scientific result/recipe changes',
        scientific_protocol_unchanged=True,training_evaluation_arguments_unchanged=True,rollback_retains_all_evidence=True)


def prepare(base=BASE,out=OUT):
    out=Path(out).resolve()
    if (out/'plan.json').exists():return verify_plan(out)
    plan=make_plan(base,out);stable(out/'plan.json',plan)
    stable(out/'PREPARED.json',dict(schema=SCHEMA+'_prepared',status='PASS',plan_sha256=sha(out/'plan.json'),source_sha256=source_identity(),applied=False))
    return plan


def verify_plan(out,*,archive_marker=False):
    out=Path(out).resolve();plan=read(out/'plan.json');prepared=read(out/'PREPARED.json')
    require(plan['schema']==SCHEMA+'_plan' and prepared['schema']==SCHEMA+'_prepared' and prepared['status']=='PASS' and
        prepared['plan_sha256']==sha(out/'plan.json') and plan['source_sha256']==prepared['source_sha256']==source_identity(),
        'Compatibility source or registered plan changed')
    require(plan['paths']==paths(plan['paths']['base'],out) and plan['relative_link_target']==Path(plan['paths']['target']).name and
        plan['before']['bytes']==MARKER_BYTES and plan['before']['sha256']==MARKER_SHA,'Compatibility paths or original bytes changed')
    require(verify_small_metadata(plan['paths'],plan['paths']['archive'] if archive_marker else None)==plan['evidence_sha256'] and
        preserved_metadata(plan['paths']['base'])==plan['preserved_metadata_sha256'],'Existing audit/manifest/finalization or scientific recipe evidence changed')
    return plan


def check_archive(plan):
    path=Path(plan['paths']['archive']);before=plan['before']
    require(os.path.lexists(path) and regular(path) and not path.is_symlink() and identity(path)==before,'Original regular inode archive changed')


def check_target(plan):
    path=Path(plan['paths']['target'])
    require(os.path.lexists(path) and regular(path) and not path.is_symlink() and path.stat().st_size==MARKER_BYTES and sha(path)==MARKER_SHA,
        'Registered JSON leaf changed or is not a regular same-byte file')


def layout(plan):
    p=plan['paths'];original=Path(p['original'])
    if original.is_symlink():
        require(os.readlink(original)==plan['relative_link_target'] and original.resolve()==Path(p['target']).resolve(),'Original marker has an unexpected alias target')
        check_target(plan);check_archive(plan);return 'ALIAS_ACTIVE'
    require(regular(original) and identity(original)==plan['before'],'Original regular marker inode/bytes changed')
    return 'ORIGINAL_REGULAR'


def temporary_link(path,target,*,hard=False):
    if os.path.lexists(path):
        if hard:require(regular(path) and not Path(path).is_symlink() and os.path.samefile(path,target),'Unexpected rollback temporary exists')
        else:require(Path(path).is_symlink() and os.readlink(path)==target,'Unexpected alias temporary exists')
    elif hard:os.link(target,path,follow_symlinks=False)
    else:Path(path).symlink_to(target)


def apply(out=OUT):
    out=Path(out).resolve();plan=verify_plan(out);p=plan['paths'];original=Path(p['original'])
    require(not (out/'ROLLED_BACK.json').exists(),'Rollback is terminal; a new explicit registration is required')
    state=layout(plan)
    if state=='ORIGINAL_REGULAR':
        if os.path.lexists(p['archive']):check_archive(plan)
        else:os.link(original,p['archive'],follow_symlinks=False);sync_directory(out)
        check_archive(plan)
        target=Path(p['target'])
        if os.path.lexists(target):check_target(plan)
        else:
            data=original.read_bytes()
            with target.open('xb') as f:f.write(data);f.flush();os.fsync(f.fileno())
            sync_directory(target.parent)
        check_target(plan)
        require(identity(original)==plan['before'],'Original marker changed before atomic swap')
        temporary=original.with_name(original.name+'.alias-'+sha(out/'plan.json')[:12]+'.tmp')
        temporary_link(temporary,plan['relative_link_target'])
        os.replace(temporary,original);sync_directory(original.parent)
    require(layout(plan)=='ALIAS_ACTIVE' and verify_small_metadata(p)==plan['evidence_sha256'] and
        source_identity()==plan['source_sha256'] and preserved_metadata(p['base'])==plan['preserved_metadata_sha256'],
        'Alias did not preserve all original metadata/source/recipe bytes')
    result=dict(schema=SCHEMA+'_applied',status='PASS',plan_sha256=sha(out/'plan.json'),source_sha256_before=plan['source_sha256'],
        source_sha256_after=source_identity(),original_before=plan['before'],original_after_read_sha256=sha(original),original_after_read_bytes=original.stat().st_size,
        original_is_relative_symlink=True,relative_link_target=os.readlink(original),canonical_target=str(original.resolve()),archive=identity(p['archive']),
        no_missing_path_window='os.replace of a prepared symlink over the still-existing original name',
        old_source_recipes_and_scientific_bytes_unchanged=True,verifier_code_and_runtime_unchanged=True,evidence_sha256=plan['evidence_sha256'])
    stable(out/'APPLIED.json',result)
    marker=dict(schema=SCHEMA,status='PASS',plan_sha256=sha(out/'plan.json'),
        files_sha256={n:sha(out/n) for n in ('plan.json','PREPARED.json','APPLIED.json','original_marker_regular.json')},
        evidence_sha256={**plan['evidence_sha256'],**plan['preserved_metadata_sha256'],str(original):MARKER_SHA,str(Path(p['target'])):MARKER_SHA},
        scientific_protocol_changed=False,GT_read=False,source_or_runtime_changed=False)
    stable(out/'COMPLETE.json',marker);return marker


def rollback(out=OUT):
    out=Path(out).resolve();plan=verify_plan(out,archive_marker=True);p=plan['paths'];original=Path(p['original']);check_archive(plan)
    if not original.is_symlink():
        require(regular(original) and identity(original)==plan['before'] and (out/'ROLLED_BACK.json').exists(),'No active alias to roll back')
        return read(out/'ROLLED_BACK.json')
    require(os.readlink(original)==plan['relative_link_target'] and original.resolve()==Path(p['target']).resolve(),'Refuse rollback of an unexpected replacement path')
    temporary=original.with_name(original.name+'.rollback-'+sha(out/'plan.json')[:12]+'.tmp')
    temporary_link(temporary,p['archive'],hard=True)
    require(original.is_symlink() and os.readlink(original)==plan['relative_link_target'],'Alias changed before rollback')
    os.replace(temporary,original);sync_directory(original.parent)
    require(layout(plan)=='ORIGINAL_REGULAR','Rollback did not restore the exact original inode')
    result=dict(schema=SCHEMA+'_rollback',status='PASS',plan_sha256=sha(out/'plan.json'),original_restored=identity(original),
        compatibility_removed=True,all_alias_and_applied_evidence_retained=True,warning='Original verifier will again reject this legacy suffix; no scientific bytes changed')
    stable(out/'ROLLED_BACK.json',result);return result


def status(out=OUT):
    plan=verify_plan(out);state=layout(plan)
    return dict(schema=SCHEMA+'_status',status='ROLLED_BACK' if (Path(out)/'ROLLED_BACK.json').exists() else 'APPLIED' if state=='ALIAS_ACTIVE' and (Path(out)/'COMPLETE.json').exists() else 'NEEDS_SEAL' if state=='ALIAS_ACTIVE' else 'PREPARED',layout=state)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('mode',choices=('prepare','status','apply','rollback'))
    parser.add_argument('--base',type=Path,default=BASE);parser.add_argument('--out',type=Path,default=OUT);args=parser.parse_args(argv)
    if args.mode=='prepare':result=prepare(args.base,args.out)
    else:
        require(args.out.is_dir(),'Prepare the registered compatibility plan first')
        with (args.out/'layout.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            result={'status':status,'apply':apply,'rollback':rollback}[args.mode](args.out)
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':main()
