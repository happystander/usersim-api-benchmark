#!/usr/bin/env python3
"""CPU-only, key-only result mirror; no remote writes or GPU operations.

Detach with subprocess.Popen([... '--plan-sha', SHA], start_new_session=True,
stdin=DEVNULL, stdout=local_log, stderr=STDOUT). This worker holds one local lock,
retries SSH failures, polls at most every 300 seconds and exits after the new
report is mirrored. A divergent local exp_res.md is preserved, with a separately
saved remote snapshots and explicit status. MD and consolidation metadata share
the existing append lock and a recoverable journal. No runtime source is edited.
"""
from __future__ import annotations
import argparse
import base64
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import time
from datetime import datetime

ROOT=Path(__file__).resolve().parents[1]
OLD='decider_amazon_sasrec_rl50k_20261011'
NEW='amazon_sasrec_decider_rerank_v2_20261013'
ALIAS='laya-l20-lyq'
ALLOWED={'report.md','comparison.json','per_query.jsonl','COMPLETE'}
_metadata_spec=importlib.util.spec_from_file_location('mirror_append_metadata',ROOT/'scripts/append_mixed_experiment_report.py')
_metadata_helper=importlib.util.module_from_spec(_metadata_spec);_metadata_spec.loader.exec_module(_metadata_helper)
verify_metadata=_metadata_helper.verify_metadata


def sha(value):return hashlib.sha256(value).hexdigest()
def read(path):return json.loads(Path(path).read_text())
def now():return datetime.now().astimezone().isoformat(timespec='seconds')
def require(condition,message):
    if not condition:raise ValueError(message)


def fsync_directory(path):
    descriptor=os.open(path,os.O_RDONLY|os.O_DIRECTORY)
    try:os.fsync(descriptor)
    finally:os.close(descriptor)


def atomic(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+f'.tmp.{os.getpid()}')
    with temporary.open('wb') as handle:
        handle.write(json.dumps(value,sort_keys=True,indent=2).encode()+b'\n');handle.flush();os.fsync(handle.fileno())
    temporary.replace(path);fsync_directory(path.parent)


REMOTE_PROGRAM=r'''
import base64,fcntl,hashlib,json,sys
from pathlib import Path
root=Path(cfg['root']).resolve()
new=root/'runs'/cfg['new'];old=root/'runs'/cfg['old']
plan_bytes=(new/'plan.json').read_bytes()
actual=hashlib.sha256(plan_bytes).hexdigest()
if actual!=cfg['plan_sha']:
 print(json.dumps({'status':'PLAN_MISMATCH','actual_plan_sha':actual}));raise SystemExit(0)
plan=json.loads(plan_bytes)
helper=root/'scripts/amazon_rerank_campaign_common.py'
if hashlib.sha256(helper.read_bytes()).hexdigest()!=plan['source_sha256'][str(helper)]:
 raise ValueError('Frozen read-only verification helper changed')
sys.path.insert(0,str(root/'scripts'))
import amazon_rerank_campaign_common as common
metadata_helper=root/'scripts/append_mixed_experiment_report.py'
if hashlib.sha256(metadata_helper.read_bytes()).hexdigest()!=plan['source_sha256'][str(metadata_helper)]:
 raise ValueError('Frozen metadata verification helper changed')
from append_mixed_experiment_report import verify_metadata
def blob(path):
 data=path.read_bytes()
 return {'sha256':hashlib.sha256(data).hexdigest(),'n_bytes':len(data),'base64':base64.b64encode(data).decode()}
result={'status':'PASS','plan_sha':actual,'old_complete':(old/'COMPLETE').exists(),
        'new_complete':(new/'COMPLETE').exists(),'reports':{}}
for phase,campaign,needed in [('old',old,cfg['fetch_old']),('new',new,cfg['fetch_new'])]:
 if not needed or not (campaign/'COMPLETE').exists():continue
 common.verify_seal(campaign)
 directory=campaign/'final_report';marker=common.verify_seal(directory)
 names=set(marker['files_sha256'])
 required={'report.md','comparison.json'}|({'per_query.jsonl'} if phase=='new' else set())
 if not required<=names or names-{'report.md','comparison.json','per_query.jsonl'}:
  raise ValueError('Unexpected complete report file inventory')
 files={name:blob(directory/name) for name in sorted(names)}
 for name,spec in files.items():
  if spec['sha256']!=marker['files_sha256'][name]:raise ValueError('Report changed during read')
 files['COMPLETE']=blob(directory/'COMPLETE')
 if json.loads(base64.b64decode(files['COMPLETE']['base64']))!=marker:raise ValueError('Completion changed during read')
 result['reports'][phase]={'files':files,'campaign_complete_sha256':common.digest(campaign/'COMPLETE'),
                           'remote_seals_verified':True}
lock=root/'results/exp_res_append.lock'
# Both files are read under the existing cooperative lock; no path is created.
with lock.open('rb') as handle:
 fcntl.flock(handle,fcntl.LOCK_SH)
 result['exp_res']=blob(root/'exp_res.md')
 result['exp_res_metadata']=blob(root/'results/exp_res_consolidation.json')
 verify_metadata(json.loads(base64.b64decode(result['exp_res_metadata']['base64'])),
                 base64.b64decode(result['exp_res']['base64']),root/'exp_res.md')
print(json.dumps(result,separators=(',',':')))
'''


def fetch_remote(remote_root,plan_sha,*,fetch_old=True,fetch_new=True,timeout=60):
    cfg={'root':str(remote_root),'plan_sha':plan_sha,'old':OLD,'new':NEW,'fetch_old':fetch_old,'fetch_new':fetch_new}
    program='cfg='+repr(cfg)+'\n'+REMOTE_PROGRAM
    command=['ssh','-o','BatchMode=yes','-o','PreferredAuthentications=publickey','-o','PasswordAuthentication=no',
             '-o','KbdInteractiveAuthentication=no','-o','StrictHostKeyChecking=yes','-o','ConnectTimeout=10',
             '-o','ServerAliveInterval=10','-o','ServerAliveCountMax=2',ALIAS,'python3 -B -']
    result=subprocess.run(command,input=program.encode(),stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=timeout)
    require(result.returncode==0,'SSH/read-only verification failed: '+result.stderr.decode(errors='replace')[-2000:])
    return json.loads(result.stdout)


def decode_blob(spec):
    data=base64.b64decode(spec['base64'],validate=True)
    require(len(data)==spec['n_bytes'] and sha(data)==spec['sha256'],'Transferred bytes differ from remote SHA')
    return data


def immutable_file(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():require(path.read_bytes()==data,'Existing immutable mirror file changed');return
    temporary=path.with_name(path.name+f'.tmp.{os.getpid()}.{time.monotonic_ns()}')
    try:
        with temporary.open('xb') as handle:handle.write(data);handle.flush();os.fsync(handle.fileno())
        try:
            os.link(temporary,path)  # Atomic publication without replacing any concurrent file.
            fsync_directory(path.parent)
        except FileExistsError:require(path.read_bytes()==data,'Concurrent immutable mirror file changed')
    finally:temporary.unlink(missing_ok=True)


def validate_report(payload,phase):
    require(payload.get('remote_seals_verified') is True,'Remote report was not independently sealed')
    files=payload['files'];required={'report.md','comparison.json','COMPLETE'}|({'per_query.jsonl'} if phase=='new' else set())
    require(required<=set(files) and set(files)<=ALLOWED,'Unexpected report inventory')
    decoded={name:decode_blob(spec) for name,spec in files.items()}
    marker=json.loads(decoded['COMPLETE']);require(marker.get('status')=='PASS','Transferred report seal failed')
    require(set(marker['files_sha256'])==set(files)-{'COMPLETE'} and all(sha(decoded[name])==expected for name,expected in marker['files_sha256'].items()),'Report file SHA differs from COMPLETE')
    return decoded


def copy_report(payload,phase,root,mirror):
    files=validate_report(payload,phase);complete_sha=sha(files['COMPLETE'])
    snapshot=mirror/'reports'/f'{phase}.{complete_sha}'
    snapshot.mkdir(parents=True,exist_ok=True)
    for name,data in files.items():immutable_file(snapshot/name,data)
    canonical=root/'runs'/(OLD if phase=='old' else NEW)/'final_report'
    conflict=False
    try:canonical.mkdir(parents=True,exist_ok=False)
    except FileExistsError:
        conflict=any((canonical/name).exists() and (not (canonical/name).is_file() or (canonical/name).read_bytes()!=data) for name,data in files.items())
    if not conflict:
        for name,data in files.items():
            try:immutable_file(canonical/name,data)
            except (FileExistsError,ValueError):conflict=True;break
    return {'status':'PASS','snapshot':str(snapshot),'canonical':str(canonical),'canonical_conflict_preserved':conflict,
            'report_complete_sha256':complete_sha,'campaign_complete_sha256':payload['campaign_complete_sha256'],
            'files_sha256':{name:sha(data) for name,data in files.items()},'remote_seals_verified':True}


def metadata_extension(prior,updated):
    """Permit appender updates while retaining all local historical metadata."""
    mutable={'output_sha256','output_bytes','output_lines','updated_at','n_sources',
             'source_table_rows','local_links_checked'}
    arrays={'sources','appends','rebased_links'}
    for name in arrays:
        old=prior.get(name,[]);new=updated.get(name,[])
        require(isinstance(old,list) and isinstance(new,list) and new[:len(old)]==old,
                'Historical metadata array diverged: '+name)
    for name,value in prior.items():
        if name not in mutable|arrays:require(updated.get(name)==value,'Local metadata changed: '+name)
    for name in ('n_sources','source_table_rows','local_links_checked'):
        require(updated.get(name,0)>=prior.get(name,0),'Metadata count decreased: '+name)


def conflict(result,reason,*,updated=False):
    return {**result,'status':'DIVERGENCE','reason':reason,'canonical_updated':updated}


def append_document(canonical,current,target):
    # Appending preserves unrelated concurrent notes; inode replacement is detected.
    descriptor=os.open(canonical,os.O_WRONLY|os.O_APPEND)
    try:
        opened=os.fstat(descriptor)
        if canonical.read_bytes()!=current or canonical.stat().st_ino!=opened.st_ino:return False,False
        tail=memoryview(target)[len(current):]
        while tail:
            n=os.write(descriptor,tail);require(n>0,'Failed document append');tail=tail[n:]
        os.fsync(descriptor)
    finally:os.close(descriptor)
    return canonical.read_bytes()==target,True


def publish_metadata(path,data,prior_bytes,canonical,target):
    """Publish exact remote bytes only while both canonical files remain expected."""
    temporary=path.with_name(path.name+f'.mirror.tmp.{os.getpid()}')
    try:
        with temporary.open('wb') as handle:
            handle.write(data);handle.flush();os.fsync(handle.fileno())
        if canonical.read_bytes()!=target or path.read_bytes()!=prior_bytes:return False
        os.replace(temporary,path);fsync_directory(path.parent)
        return canonical.read_bytes()==target and path.read_bytes()==data
    finally:temporary.unlink(missing_ok=True)


def finish_transaction(transaction,canonical,metadata_path):
    plan=read(transaction/'plan.json')
    prior=(transaction/'previous_document.md').read_bytes()
    prior_metadata=(transaction/'previous_metadata.json').read_bytes()
    target=(transaction/'target_document.md').read_bytes()
    target_metadata=(transaction/'target_metadata.json').read_bytes()
    require(plan=={'prior_document_sha256':sha(prior),'prior_metadata_sha256':sha(prior_metadata),
                   'target_document_sha256':sha(target),'target_metadata_sha256':sha(target_metadata)},
            'Mirror transaction backup/plan changed')
    verify_metadata(json.loads(prior_metadata),prior,canonical)
    verify_metadata(json.loads(target_metadata),target,canonical)
    metadata_extension(json.loads(prior_metadata),json.loads(target_metadata))
    require(target.startswith(prior),'Mirror transaction would replace prior document')
    current=canonical.read_bytes();current_metadata=metadata_path.read_bytes()
    if current!=target and current.startswith(target):
        # A cooperating local appender may have run after our metadata commit but
        # before the completion journal was published. Preserve that extension.
        try:
            verify_metadata(json.loads(current_metadata),current,canonical)
            metadata_extension(json.loads(target_metadata),json.loads(current_metadata))
        except (ValueError,KeyError,TypeError,UnicodeError):pass
        else:
            atomic(transaction/'COMPLETE',{'status':'PASS',**plan})
            return True,'',False
    if not (target.startswith(current) and current.startswith(prior)):
        return False,'Local document changed during interrupted append',False
    if current_metadata not in (prior_metadata,target_metadata):
        return False,'Local metadata changed during interrupted append',False
    if current_metadata==target_metadata and current!=target:
        return False,'New metadata with incomplete document',False
    updated=False
    if current!=target:
        completed,updated=append_document(canonical,current,target)
        if not completed:return False,'Local document changed during append',updated
    if current_metadata!=target_metadata and not publish_metadata(metadata_path,target_metadata,current_metadata,canonical,target):
        return False,'Local document or metadata changed before metadata publication',updated
    verify_metadata(json.loads(metadata_path.read_bytes()),canonical.read_bytes(),canonical)
    atomic(transaction/'COMPLETE',{'status':'PASS',**plan})
    return True,'',updated


def sync_exp_res(remote_spec,metadata_spec,root,mirror,initial_prefix):
    remote=decode_blob(remote_spec);remote_metadata=decode_blob(metadata_spec)
    snapshot=mirror/'exp_res_snapshots'/f'{sha(remote)}.md'
    metadata_snapshot=mirror/'metadata_snapshots'/f'{sha(remote_metadata)}.json'
    immutable_file(snapshot,remote);immutable_file(metadata_snapshot,remote_metadata)
    canonical=root/'exp_res.md';metadata_path=root/'results/exp_res_consolidation.json'
    lock=root/'results/exp_res_append.lock';lock.parent.mkdir(parents=True,exist_ok=True)
    result={'remote_snapshot':str(snapshot),'remote_metadata_snapshot':str(metadata_snapshot),
            'remote_sha256':sha(remote),'remote_metadata_sha256':sha(remote_metadata)}
    # The old-root output alias resolves locally, so remote metadata needs no rewrite.
    try:verify_metadata(json.loads(remote_metadata),remote,canonical)
    except (ValueError,KeyError,TypeError,UnicodeError) as error:return conflict(result,'Invalid remote metadata: '+str(error))
    with lock.open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        if not canonical.is_file() or not metadata_path.is_file():return conflict(result,'Local canonical document/metadata missing')
        journal=mirror/'exp_res_transaction.json'
        if journal.exists():
            pending=read(journal)
            require(pending['status'] in ('PLANNED','COMPLETE'),'Invalid mirror journal status')
            if pending['status']=='PLANNED':
                transaction=mirror/'transactions'/pending['transaction']
                require(transaction.parent==mirror/'transactions','Invalid mirror journal path')
                done,reason,updated=finish_transaction(transaction,canonical,metadata_path)
                if not done:return conflict(result,reason,updated=updated)
                atomic(journal,{**pending,'status':'COMPLETE'})
        current=canonical.read_bytes();current_metadata=metadata_path.read_bytes()
        result.update(local_sha256=sha(current),local_metadata_sha256=sha(current_metadata),
                      initial_prefix_preserved=current.startswith(initial_prefix))
        try:
            local_metadata=json.loads(current_metadata)
            verify_metadata(local_metadata,current,canonical)
            initial_metadata=mirror/'initial_metadata.json'
            if initial_metadata.exists():metadata_extension(read(initial_metadata),local_metadata)
            metadata_extension(local_metadata,json.loads(remote_metadata))
        except (ValueError,KeyError,TypeError,UnicodeError) as error:return conflict(result,'Metadata divergence: '+str(error))
        if not current.startswith(initial_prefix) or not remote.startswith(current):return conflict(result,'Document prefix diverged')
        if current==remote:
            if json.loads(current_metadata)!=json.loads(remote_metadata):return conflict(result,'Metadata differs without a document append')
            return {**result,'status':'PASS','canonical_updated':False,'metadata_validated':True}
        transaction_id=sha(remote)+'.'+sha(remote_metadata)
        transaction=mirror/'transactions'/transaction_id
        plan={'prior_document_sha256':sha(current),'prior_metadata_sha256':sha(current_metadata),
              'target_document_sha256':sha(remote),'target_metadata_sha256':sha(remote_metadata)}
        for name,data in {'previous_document.md':current,'previous_metadata.json':current_metadata,
                          'target_document.md':remote,'target_metadata.json':remote_metadata,
                          'plan.json':(json.dumps(plan,sort_keys=True,indent=2)+'\n').encode()}.items():
            immutable_file(transaction/name,data)
        # Backups and the journal are durable before any append can happen.
        atomic(journal,{'status':'PLANNED','transaction':transaction_id})
        done,reason,updated=finish_transaction(transaction,canonical,metadata_path)
        if not done:
            return {**conflict(result,reason,updated=updated),
                    'status':'LOCAL_CONCURRENT_CHANGE','local_sha256':sha(canonical.read_bytes())}
        atomic(journal,{'status':'COMPLETE','transaction':transaction_id})
        return {**result,'status':'PASS','canonical_updated':True,'local_sha256':sha(remote),
                'local_metadata_sha256':sha(remote_metadata),'metadata_validated':True,'initial_prefix_preserved':True}


def initial_prefix(root,mirror):
    path=mirror/'initial_exp_res.bin';canonical=root/'exp_res.md'
    if not path.exists():
        with (root/'results/exp_res_append.lock').open('a') as handle:
            fcntl.flock(handle,fcntl.LOCK_EX)
            content=canonical.read_bytes();metadata=(root/'results/exp_res_consolidation.json').read_bytes()
            current_metadata=json.loads(metadata)
            verify_metadata(current_metadata,content,canonical)
            initial_metadata=mirror/'initial_metadata.json'
            if initial_metadata.exists():
                # Initialization may have stopped after metadata publication. A
                # valid local append since then must retain the original prefix.
                saved=read(initial_metadata);length=saved['output_bytes']
                require(isinstance(length,int) and 0<=length<=len(content),
                        'Initial metadata/document prefix diverged')
                prefix=content[:length]
                verify_metadata(saved,prefix,canonical)
                metadata_extension(saved,current_metadata)
                immutable_file(path,prefix)
            else:
                immutable_file(initial_metadata,metadata)
                immutable_file(path,content)
    return path.read_bytes()


def step(args,state,mirror,prefix):
    payload=fetch_remote(args.remote_root,args.plan_sha,fetch_old='old' not in state.get('reports',{}),fetch_new='new' not in state.get('reports',{}),timeout=args.ssh_timeout)
    require(payload['status']!='PLAN_MISMATCH','Remote plan SHA changed; refusing a different experiment')
    require(payload.get('status')=='PASS' and payload.get('plan_sha')==args.plan_sha,'Unbound remote result')
    reports=dict(state.get('reports',{}))
    for phase,report in payload['reports'].items():reports[phase]=copy_report(report,phase,args.local_root,mirror)
    document=sync_exp_res(payload['exp_res'],payload['exp_res_metadata'],args.local_root,mirror,prefix)
    complete='new' in reports
    return {'state':'complete' if complete else 'waiting','time':now(),'pid':os.getpid(),'plan_sha':args.plan_sha,
            'old_complete':payload['old_complete'],'new_complete':payload['new_complete'],'reports':reports,
            'exp_res':document,'document_divergence_preserved':document['status']!='PASS'}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan-sha',required=True);p.add_argument('--remote-root',type=Path,default=Path('/data2/lyq/laya_sim'))
    p.add_argument('--local-root',type=Path,default=ROOT);p.add_argument('--poll-seconds',type=int,default=60)
    p.add_argument('--ssh-timeout',type=int,default=60);p.add_argument('--once',action='store_true')
    args=p.parse_args(argv);require(re.fullmatch('[0-9a-f]{64}',args.plan_sha) is not None,'Plan SHA must be lowercase SHA256')
    require(1<=args.poll_seconds<=300 and 1<=args.ssh_timeout<=60,'Poll <=300 seconds; SSH wait <=60 seconds')
    args.local_root=args.local_root.resolve();require(args.remote_root.is_absolute(),'Remote root must be absolute')
    mirror=args.local_root/'runs'/NEW/'remote_mirror';mirror.mkdir(parents=True,exist_ok=True)
    with (mirror/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        status_path=mirror/'status.json';state=read(status_path) if status_path.exists() else {}
        require(not state or state.get('plan_sha')==args.plan_sha,'Local mirror belongs to another frozen plan')
        prefix=initial_prefix(args.local_root,mirror)
        while True:
            try:
                state=step(args,state,mirror,prefix);atomic(status_path,state)
            except (OSError,ValueError,KeyError,TypeError,UnicodeError,subprocess.TimeoutExpired) as error:
                state={**state,'state':'retrying','time':now(),'pid':os.getpid(),'plan_sha':args.plan_sha,'error':str(error)}
                atomic(status_path,state)
            if args.once or state.get('state')=='complete':return state
            time.sleep(args.poll_seconds)


if __name__=='__main__':main()
