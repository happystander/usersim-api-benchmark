"""Predeclare a fixed compute-budget source cohort without looking at labels.

All10000 MovieLens rows plus the lowest seed/UID hashes for2000 questions per
KuaiSAR task. Labels are copied only by a separate explicit score-sidecar mode
after the inference-input selection has been sealed. Natural class rates are
retained; neither outcomes nor model scores enter selection.
"""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import heapq
import json
from pathlib import Path
from compile_native_source_test import (BASE,TOKENIZER,ROOT,SCHEMA,atomic,read,sha,jhash,
                                       require,install_readonly_guard,now,DENIED_FIELDS)

TASKS=('click','like','follow','share','complete_view','short_view','over_duration','long_view','watch_time','watch_ratio')
SEED=20261022


def hash_value(uid,seed=SEED):return hashlib.sha256((str(seed)+'\0'+uid).encode()).hexdigest()


def select(inputs,out, *, per_task=2000,expected_movie=10000,production=True):
    inputs,out=Path(inputs).resolve(),Path(out).resolve();ready=inputs.parent/'READY.json'
    require(inputs.name=='inputs.jsonl','Selection consumes canonical unlabeled inputs only')
    if production:require(per_task==2000 and expected_movie==10000,'Production cohort definition is fixed before results')
    isolation=install_readonly_guard(inputs,ready,TOKENIZER,out)
    source=read(ready);require(Path(source['inputs']['path']).resolve()==inputs,'READY points to another input')
    out.mkdir(parents=True,exist_ok=True)
    plan={'schema':'usersim_source_main_cohort_plan_v1','seed':SEED,'source_inputs':str(inputs),
        'source_inputs_sha256':source['inputs']['sha256'],'source_ready_sha256':sha(ready),
        'source_rows':source['rows'],'kuaisar_tasks':list(TASKS),'kuaisar_questions_per_task':per_task,
        'movielens_all_rows':expected_movie,'n_questions':per_task*len(TASKS)+expected_movie,
        'selection':'For each KuaiSAR task, lowest sha256(UTF8(str(seed)+NUL+row_uid)); keep every MovieLens row. No GT/class/score balancing.',
        'scope':'matched compute-budget source test, not the complete206165-row source test',
        'compiler_full_test_unchanged':True,'labels_read':False,'model_scores_read':False,
        'source_sha256':{str(Path(__file__).resolve()):sha(__file__),
            str(Path(__file__).with_name('compile_native_source_test.py').resolve()):sha(Path(__file__).with_name('compile_native_source_test.py'))},
        'isolation':isolation}
    pp=out/'selection_plan.json'
    if pp.exists():require(read(pp)==plan,'Changed predeclared cohort definition')
    else:atomic(pp,plan)
    if (out/'INPUTS_COMPLETE.json').exists():
        seal=read(out/'INPUTS_COMPLETE.json');require(seal['selection_plan_sha256']==sha(pp),'Changed sealed selection plan')
        for n,s in seal['files_sha256'].items():require(sha(out/n)==s,'Changed sealed selection payload')
        return read(out/'READY.json')
    heaps={t:[] for t in TASKS};movies=[];seen=set();counts=Counter();h=hashlib.sha256()
    with inputs.open('rb') as f:
        for index,raw in enumerate(f):
            h.update(raw);r=json.loads(raw);require(not DENIED_FIELDS.intersection(r),'Inference input embeds GT')
            uid=r['row_uid'];require(uid not in seen,'Duplicate source UID');seen.add(uid);counts[r['domain']]+=1
            x={'row_uid':uid,'source_row_index':index,'domain':r['domain'],'task':r['task'],
                'selection_hash':hash_value(uid),'native_input_ids_sha256':r['metadata_sanitized']['native_input_ids_sha256'],
                'input_row_sha256':jhash(r)}
            if r['domain']=='movielens':movies.append(x)
            else:
                require(r['domain']=='kuaisar' and r['task'] in heaps,'Unexpected fixed source task/domain')
                heap=heaps[r['task']];candidate=(-int(x['selection_hash'],16),uid,x)
                if len(heap)<per_task:heapq.heappush(heap,candidate)
                elif candidate[0]>heap[0][0]:heapq.heapreplace(heap,candidate)
    require(h.hexdigest()==plan['source_inputs_sha256'] and len(seen)==plan['source_rows'],'Full source input hash/denominator changed')
    require(len(movies)==expected_movie and all(len(v)==per_task for v in heaps.values()),'Not enough fixed per-task/source rows')
    chosen=movies+[x[2] for heap in heaps.values() for x in heap];chosen.sort(key=lambda r:r['source_row_index'])
    require(len(chosen)==plan['n_questions'],'Wrong selected question count')
    selected={r['row_uid']:r for r in chosen};up=out/'selected_uids.jsonl'
    with up.open('w') as f:
        for x in chosen:f.write(json.dumps(x,ensure_ascii=False,separators=(',',':'))+'\n')
    ip=out/'inputs.jsonl';written=set();index_set=selected_indices(chosen)
    with inputs.open('rb') as source_file,ip.open('wb') as target:
        for index,raw in enumerate(source_file):
            # The fixed source index is sufficient; verify UID and whole-row hash
            # before preserving the exact original input line bytes.
            if index not in index_set:continue
            row=json.loads(raw);x=selected[row['row_uid']]
            require(x['source_row_index']==index and x['input_row_sha256']==jhash(row),'Selected row/source mapping changed')
            target.write(raw);written.add(row['row_uid'])
    require(written==set(selected),'Selected input coverage differs')
    info={'schema':'usersim_source_main_cohort_v1','rows':len(chosen),'domains':{'movielens':expected_movie,'kuaisar':len(chosen)-expected_movie},
        'tasks':dict(Counter(x['domain']+'/'+x['task'] for x in chosen)),
        'inputs':{'path':str(ip),'sha256':sha(ip),'bytes':ip.stat().st_size,'rows':len(chosen)},
        'selection':{'path':str(up),'sha256':sha(up),'bytes':up.stat().st_size,'rows':len(chosen)},
        'selected_uids_sha256':sha(up),'source_input_sha256':plan['source_inputs_sha256'],
        'selection_plan_sha256':sha(pp),'source_rows':plan['source_rows'],'labels_read':False,
        'scope':plan['scope'],'at':now()}
    atomic(out/'READY.json',info);atomic(out/'INPUTS_COMPLETE.json',{'status':'PASS',
        'selection_plan_sha256':sha(pp),'files_sha256':{n:sha(out/n) for n in ('selection_plan.json','selected_uids.jsonl','inputs.jsonl','READY.json')},'labels_read':False})
    return info


def selected_indices(chosen):
    # Only used once by the caller; explicit helper keeps the mapping auditable.
    return {x['source_row_index'] for x in chosen}


def extract_score_labels(directory,source_labels):
    directory,source_labels=Path(directory).resolve(),Path(source_labels).resolve()
    seal=read(directory/'INPUTS_COMPLETE.json')
    require(seal['status']=='PASS','Inference selection is not sealed')
    for n,s in seal['files_sha256'].items():require(sha(directory/n)==s,'Selected inference inputs changed')
    labels_ready=directory/'LABELS_READY.json'
    if labels_ready.exists():
        info=read(labels_ready);require(sha(directory/'labels.jsonl')==info['labels_sha256'],'Changed copied score labels');return info
    chosen={json.loads(line)['row_uid'] for line in (directory/'selected_uids.jsonl').open()}
    found=set();dst=directory/'labels.jsonl';source_sha=sha(source_labels)
    original_ready=read(source_labels.parent/'READY.json')
    require(Path(original_ready['labels']['path']).resolve()==source_labels
        and original_ready['labels']['sha256']==source_sha,'Score sidecar is not the original sealed source labels')
    with source_labels.open('rb') as source,dst.open('wb') as target:
        for raw in source:
            row=json.loads(raw)
            if row['row_uid'] not in chosen:continue
            require(row['row_uid'] not in found,'Duplicate source label UID');found.add(row['row_uid']);target.write(raw)
    require(found==chosen,'Score-sidecar lacks fixed selected UID coverage')
    info={'schema':'usersim_source_main_score_sidecar_v1','status':'PASS','rows':len(found),
        'selection_seal_sha256':sha(directory/'INPUTS_COMPLETE.json'),'source_labels_path':str(source_labels),
        'source_labels_sha256':source_sha,'labels_sha256':sha(dst),'selection_already_sealed_before_label_open':True,
        'labels_used_for_selection':False,'at':now()}
    atomic(labels_ready,info);return info


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=('select','score-labels'))
    p.add_argument('--inputs',type=Path,default=BASE/'runs/data/source_test/inputs.jsonl')
    p.add_argument('--out',type=Path,default=BASE/'runs/data/source_test_main30000')
    p.add_argument('--source-labels',type=Path,default=BASE/'runs/data/source_test/labels.jsonl')
    a=p.parse_args();r=select(a.inputs,a.out) if a.mode=='select' else extract_score_labels(a.out,a.source_labels)
    print(json.dumps({'status':'PASS','rows':r['rows'],'out':str(a.out)}),flush=True)


if __name__=='__main__':main()
