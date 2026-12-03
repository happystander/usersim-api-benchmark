"""Exact domain partitions of the already sealed matched30000 input cohort.

Input-only partition seals precede any label read. Every MovieLens/KuaiSAR row
is retained; no additional class balancing, token filtering or sampling occurs.
"""
from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path
from compile_native_source_test import BASE,atomic,read,sha,require,now,DENIED_FIELDS


def partition(directory, *, production=True):
    directory=Path(directory).resolve();source=read(directory/'READY.json');seal=read(directory/'INPUTS_COMPLETE.json')
    for n,s in seal['files_sha256'].items():require(sha(directory/n)==s,'Changed matched input selection')
    if production:require(source['rows']==30000 and source['domains']=={'movielens':10000,'kuaisar':20000},'Unexpected matched cohort')
    if (directory/'DOMAIN_PARTITION_COMPLETE.json').exists():
        complete=read(directory/'DOMAIN_PARTITION_COMPLETE.json')
        for p,s in complete['files_sha256'].items():require(sha(directory/p)==s,'Changed exact domain partition')
        return read(directory/'domain_partition.json')
    expected=source['domains'];handles={};seen=set();uids={d:set() for d in expected};result={}
    for domain in expected:
        out=directory/domain;out.mkdir(exist_ok=True);require(not (out/'READY.json').exists(),'Unsealed partition artifact retained; use a new revision')
        handles[domain]=(out/'inputs.jsonl').open('wb')
    try:
        with (directory/'inputs.jsonl').open('rb') as f:
            for raw in f:
                row=json.loads(raw);uid=row['row_uid'];d=row['domain']
                require(not DENIED_FIELDS.intersection(row) and d in handles and uid not in seen,'Invalid domain partition input')
                seen.add(uid);uids[d].add(uid);handles[d].write(raw)
    finally:
        for h in handles.values():h.close()
    require({d:len(x) for d,x in uids.items()}==expected and len(seen)==source['rows'],'Domain partition lost source questions')
    for d in expected:
        out=directory/d;ip=out/'inputs.jsonl'
        info={'schema':'usersim_matched_source_domain_v1','domain':d,'rows':len(uids[d]),
            'inputs':{'path':str(ip),'sha256':sha(ip),'bytes':ip.stat().st_size,'rows':len(uids[d])},
            'source_selection_ready_sha256':sha(directory/'READY.json'),
            'source_selection_seal_sha256':sha(directory/'INPUTS_COMPLETE.json'),
            'selection':'exact domain partition of fixed matched30000 input cohort; no further sampling or class balancing',
            'labels_read':False,'at':now()}
        atomic(out/'READY.json',info);atomic(out/'INPUTS_COMPLETE.json',{'status':'PASS',
            'files_sha256':{'inputs.jsonl':sha(ip),'READY.json':sha(out/'READY.json')},'labels_read':False})
        result[d]=info
    # Only after both unlabeled partitions are sealed do we open score sidecars.
    label_seal=read(directory/'LABELS_READY.json')
    require(label_seal['selection_seal_sha256']==sha(directory/'INPUTS_COMPLETE.json')
        and label_seal['labels_sha256']==sha(directory/'labels.jsonl'),'Matched score labels changed')
    handles={d:(directory/d/'labels.jsonl').open('wb') for d in expected};found={d:set() for d in expected}
    uid_domain={uid:d for d,uu in uids.items() for uid in uu}
    try:
        with (directory/'labels.jsonl').open('rb') as f:
            for raw in f:
                row=json.loads(raw);uid=row['row_uid'];require(uid in uid_domain,'Extra matched score-sidecar UID')
                d=uid_domain[uid];require(uid not in found[d],'Duplicate matched score-sidecar UID')
                found[d].add(uid);handles[d].write(raw)
    finally:
        for h in handles.values():h.close()
    require(found==uids,'Domain label coverage differs from fixed input partition')
    outputs={}
    for d in expected:
        out=directory/d;lp=out/'labels.jsonl'
        labels={'schema':'usersim_matched_source_domain_sidecar_v1','status':'PASS','rows':len(found[d]),
            'input_seal_sha256':sha(out/'INPUTS_COMPLETE.json'),'labels_sha256':sha(lp),
            'source_sidecar_seal_sha256':sha(directory/'LABELS_READY.json'),'labels_used_for_selection':False}
        atomic(out/'LABELS_READY.json',labels)
        atomic(out/'COMPLETE',{'status':'PASS','files_sha256':{n:sha(out/n) for n in ('inputs.jsonl','labels.jsonl','READY.json','INPUTS_COMPLETE.json','LABELS_READY.json')}})
        outputs[d]={**result[d],'labels':{'path':str(lp),'sha256':sha(lp),'bytes':lp.stat().st_size,'rows':len(found[d])},
            'complete_sha256':sha(out/'COMPLETE')}
    atomic(directory/'domain_partition.json',outputs)
    atomic(directory/'DOMAIN_PARTITION_COMPLETE.json',{'status':'PASS',
        'source_input_seal_sha256':sha(directory/'INPUTS_COMPLETE.json'),
        'files_sha256':{'domain_partition.json':sha(directory/'domain_partition.json'),
                       **{f'{d}/{n}':sha(directory/d/n) for d in expected for n in ('inputs.jsonl','labels.jsonl','READY.json','INPUTS_COMPLETE.json','LABELS_READY.json','COMPLETE')}}})
    return outputs


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--directory',type=Path,default=BASE/'runs/data/source_test_main30000')
    a=p.parse_args();r=partition(a.directory);print(json.dumps({'status':'PASS','counts':{k:v['rows'] for k,v in r.items()}}))
