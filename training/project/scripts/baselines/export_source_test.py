"""Additional fixed original source-test export, never a validation remainder.

Baseline train/validation is fixed before this export. Historical Decider runs
may have previously evaluated these pools: this is not claimed as a previously
unseen end-to-end test for the historical development process.
"""
from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import numpy as np
from prepare_benchmark import ROOT,TOKENIZER,Native,rows,digest,jhash,require,write_json,make_example

KUAI=ROOT/'data/processed/kev_kuaisar_balanced100k_mmlu10k_v2_uniform'
MOVIE=ROOT/'data/processed/decider_movielens32m_enriched_balanced100k_10k_v1'
DEFAULT_DATA=Path('/data3/lyq/usersim_baselines_20261022/runs/data')

def iter_movie(tokenizer,pins):
    native=Native(MOVIE,'test');pins.update(native.pins())
    for i in range(len(native.gold)):
        md=native.metadata(i);meta=md['metadata'];ids=native.ids(i)
        yield make_example(tokenizer.decode(ids,skip_special_tokens=False),row_uid=md['ex_id'],domain='movielens',task='rating',user_id=meta['user_id'],values=meta['rating_values'],ordered=True,label=int(native.gold[i]),meta=meta,native_index=i,native_ids_sha256=jhash(ids))

def iter_kuai(pins):
    # Cache label-independent canonical question suffixes. The first32 original
    # requests are checked against the original encode_question IDs and golds;
    # the same rendering contract then runs with the Rust tokenizer directly.
    sys.path[:0]=[str(ROOT/'src'),str(ROOT/'vendor/decider')]
    from transformers import AutoTokenizer
    from tokenizers import Tokenizer
    from decider_usersim.data import encode_question
    from decider.systemone import render_question,render_state
    original=AutoTokenizer.from_pretrained(str(TOKENIZER.parent),local_files_only=True,trust_remote_code=True)
    fast=Tokenizer.from_file(str(TOKENIZER));cache={};equivalence=0
    for name in ('test.jsonl','manifest.json','COMPLETE'):
        p=KUAI/name;pins[str(p)]={'sha256':digest(p),'bytes':p.stat().st_size}
    for rel in ['src/decider_usersim/data.py','vendor/decider/decider/systemone.py','vendor/decider/decider/prompt.py']:
        p=ROOT/rel;pins[str(p)]={'sha256':digest(p),'bytes':p.stat().st_size}
    manifest=json.loads((KUAI/'manifest.json').read_text())
    expected=manifest['splits']['test'].get('sha256',manifest['splits']['test'].get('source_sha256'))
    if expected is not None:require(digest(KUAI/'test.jsonl')==expected,'Original KuaiSAR test changed')
    seen=0
    for n,request in enumerate(rows(KUAI/'test.jsonl')):
        context_ids=fast.encode('Context:\n'+render_state(request['state']),add_special_tokens=False).ids
        require(request['_meta']['split']=='test','Wrong original KuaiSAR split')
        for task,spec in request['questions'].items():
            require(task not in {'search','search_item_related'},'Search question in fixed source test')
            public={k:v for k,v in spec.items() if k in ('type','instructions','criteria')};public['isolated']=False
            key=json.dumps(public,sort_keys=True)
            if key not in cache:
                q=render_question(public)
                suffix='\n\nQuestion: '+q['question']+'\nOptions:'+''.join('\n('+chr(65+i)+') '+o for i,o in enumerate(q['options']))+'\nAnswer: ('
                cache[key]=(q,fast.encode(suffix,add_special_tokens=False).ids)
            q,suffix_ids=cache[key];k=len(q['options']);gold=spec['label']
            if q['type']=='noul':require(type(gold) is bool,'Binary GT must be bool');gold=int(gold)
            elif q['type']=='score':require(type(gold) is int and 0<=gold<k,'Ordinal GT outside options')
            else:gold=q['names'].index(gold)
            ids=context_ids[:8192-len(suffix_ids)]+suffix_ids
            if n<32:
                item=encode_question(original,request,task,8192,source_record_index=n,context_ids=context_ids)
                require(item['ids']==ids and item['golds']==[gold] and item['nopts']==[k],'Optimized renderer differs from original');equivalence+=1
            meta={**request['_meta'],'domain':'kuaisar'}
            uid=meta['id']+'/question/'+task
            yield make_example(fast.decode(ids,skip_special_tokens=False),row_uid=uid,domain='kuaisar',task=task,user_id=meta['user_id'],values=list(range(k)),ordered=True,label=gold,meta=meta,native_index=seen,native_ids_sha256=jhash(ids));seen+=1
    require(equivalence>=256,'Insufficient rendering equivalence audit')
    print(json.dumps({'optimized_renderer_equivalence_questions':equivalence,'original_source_test_questions':seen}),flush=True)

def build(data=DEFAULT_DATA):
    from tokenizers import Tokenizer
    data=Path(data).resolve();out=data/'source_test';out.mkdir(exist_ok=True)
    require(not (out/'READY.json').exists(),'Refuse to overwrite source test')
    original=json.loads((data/'manifest.json').read_text())
    require(json.loads((data/'COMPLETE').read_text())['manifest_sha256']==digest(data/'manifest.json'),'Main benchmark not sealed')
    targets={};uids={};prefixes={};cutoffs={}
    for split in ('train','validation'):
        labels=list(rows(data/split/'labels.jsonl'));targets[split]={r['_provenance']['event_key'] for r in labels};uids[split]={r['row_uid'] for r in labels};prefixes[split]={r['_provenance']['time_prefix_key'] for r in labels if r['_provenance'].get('time_prefix_key') is not None};cutoffs[split]={}
        for r in labels:
            q=r['_provenance'];v=q.get('target_timestamp')
            if v is not None:cutoffs[split][q['user_key']]=max(cutoffs[split].get(q['user_key'],v),v)
    t=Tokenizer.from_file(str(TOKENIZER));pins={};counts=Counter();tasks=Counter();seen=set();events=set()
    with (out/'inputs.jsonl').open('w') as fi,(out/'labels.jsonl').open('w') as fl:
        for iterator in (iter_movie(t,pins),iter_kuai(pins)):
            for inp,lab in iterator:
                uid=inp['row_uid'];event=lab['_provenance']['event_key']
                require(uid not in seen,'Repeated source test question');seen.add(uid);events.add(event)
                require(all(uid not in uids[s] and event not in targets[s] and lab['_provenance'].get('time_prefix_key') not in prefixes[s] for s in targets),'Source-test target/time prefix overlaps train/validation')
                q=lab['_provenance'];v=q.get('target_timestamp')
                if v is not None:
                    require(all(cutoffs[s].get(q['user_key'],v-1)<v for s in cutoffs),'Source-test user precedes train/validation target')
                counts[inp['domain']]+=1;tasks[inp['domain']+'/'+inp['task']]+=1
                fi.write(json.dumps(inp,ensure_ascii=False,separators=(',',':'))+'\n');fl.write(json.dumps(lab,ensure_ascii=False,separators=(',',':'))+'\n')
                if len(seen)%5000==0:print(json.dumps({'source_test_rows':len(seen)}),flush=True)
    expected_kuai=json.loads((KUAI/'manifest.json').read_text())['splits']['test']['n_questions']
    require(counts['movielens']==10000 and counts['kuaisar']==expected_kuai,'Incomplete fixed original test')
    info={'schema':'usersim_baseline_source_test_v1','rows':len(seen),'domains':dict(counts),'tasks':dict(tasks),'unique_target_events':len(events),'sources':pins,'parent_manifest_sha256':digest(data/'manifest.json'),
          'selection':'All valid questions from original fixed temporal KuaiSAR test and all10000 sealed MovieLens test rows; no GT-based selection, balancing, or validation remainder.',
          'overlap':{s:{'question_uid':0,'target_event':0,'user_time_prefix':0,'source_target_not_after_source_test':0} for s in targets},
          'historical_contamination_scope':'These original test pools may have been evaluated during historical Decider/KEV/LaYa experiments. Baseline training does not consume them, but they are not claimed as never-seen development holdouts.',
          'builder_sha256':digest(__file__),'shared_exporter_sha256':digest(Path(__file__).with_name('prepare_benchmark.py'))}
    for k in ('inputs','labels'):
        p=out/(k+'.jsonl');info[k]={'path':str(p),'sha256':digest(p),'bytes':p.stat().st_size,'rows':len(seen)}
    info['test_forbidden_paths']={p:v['sha256'] for p,v in pins.items() if 'test.' in Path(p).name};info['test_forbidden_paths'][str(out/'labels.jsonl')]=digest(out/'labels.jsonl')
    write_json(out/'manifest.json',info);write_json(out/'READY.json',info);write_json(out/'COMPLETE',{'manifest_sha256':digest(out/'manifest.json')})
    print(json.dumps({'source_test_complete':dict(counts),'manifest_sha256':digest(out/'manifest.json')}),flush=True)
    return info

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,default=DEFAULT_DATA);a=ap.parse_args();build(a.data)
