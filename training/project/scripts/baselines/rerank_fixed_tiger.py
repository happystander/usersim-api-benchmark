#!/usr/bin/env python3
"""Label-free generic cross-encoder controls on frozen author TIGER SID pools.

These are recommendation adaptations of public general text rerankers, not
native recommendation-paper reproductions or calibrated user simulators.
Preparation/inference never open GT; metrics must be joined in another process.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime
import hashlib
from itertools import zip_longest
import json
import math
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
BASE=Path('/data3/lyq/usersim_baselines_20261022')
SCHEMA='generic_fixed_tiger_rerank_v1'
DOMAINS=('amazon_industrial','amazon_games','amazon_office')
COUNTS={'amazon_industrial':{'validation':4532,'test':4533},
    'amazon_games':{'validation':6142,'test':6142},'amazon_office':{'validation':4866,'test':4866}}
QUERY_KEYS={'sample_id','domain','user_id','split','history_item_ids','history_item_titles','history_sids'}
FORBIDDEN={'gold','golds','target','target_item_id','target_sid','target_rating','correct_index',
    'label','labels','label_index','gt_injected','gt_present','injected','ground_truth'}
MODELS={
    'qwen3_06b':{'repo':'Qwen/Qwen3-Reranker-0.6B','revision':'e61197ed45024b0ed8a2d74b80b4d909f1255473',
        'parameters':595776512,'local_dir':str(BASE/'models/Qwen3-Reranker-0.6B'),
        'official':'https://huggingface.co/Qwen/Qwen3-Reranker-0.6B',
        'score':'yes minus no raw final-token logits; monotonic to official two-token p(yes)'},
    'bge_m3':{'repo':'BAAI/bge-reranker-v2-m3','revision':'953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e',
        'parameters':567755777,'local_dir':str(BASE/'models/bge-reranker-v2-m3'),
        'official':'https://huggingface.co/BAAI/bge-reranker-v2-m3',
        'score':'raw sequence-classification relevance logit; monotonic to official sigmoid score'}}
INSTRUCTION=("Given the user's interaction history in chronological order, judge whether the candidate "
    "semantic-ID group is a plausible next interaction. Each group can contain multiple catalog items; "
    "consider all provided titles. Use only the supplied past history and candidate information.")
QWEN_PREFIX=('<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the '
    'Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n')
QWEN_SUFFIX='<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'


def require(ok,message):
    if not ok:raise ValueError(message)
def read(path):return json.loads(Path(path).read_text())
def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(4<<20),b''):h.update(block)
    return h.hexdigest()
def atomic(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.tmp.'+str(os.getpid()))
    temp.write_text(json.dumps(value,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n');os.replace(temp,path)
def rows(path):
    with Path(path).open() as f:
        for line in f:yield json.loads(line)
def gt_free(value):
    if isinstance(value,dict):
        require(not FORBIDDEN.intersection(value),'GT field in inference-only object')
        for child in value.values():gt_free(child)
    elif isinstance(value,list):
        for child in value:gt_free(child)


def install_guard(paths):
    blocked=tuple(sorted({str(Path(p).resolve()) for p in paths}))
    def guard(event,args):
        if event=='open' and args and isinstance(args[0],(str,bytes,os.PathLike)):
            p=str(Path(os.fsdecode(args[0])).resolve())
            if any(p==b or p.startswith(b+os.sep) for b in blocked):
                raise PermissionError('Fixed-pool reranker forbids GT access: '+p)
    sys.addaudithook(guard);return list(blocked)


def sealed(path,manifest_name='manifest.json'):
    path=Path(path).resolve();seal=read(path/'COMPLETE')
    require(seal.get('status')=='PASS','Source is not COMPLETE/PASS')
    require(seal.get('manifest_sha256')==sha(path/manifest_name),'Changed source manifest')
    return read(path/manifest_name),seal


def file_pin(directory,name,expected):
    path=(Path(directory)/name).resolve()
    require(path.is_relative_to(Path(directory).resolve()),'Source path escape')
    require(sha(path)==expected,'Changed frozen source: '+str(path))
    return {'path':str(path),'sha256':expected,'bytes':path.stat().st_size}


def build_input(query,ranking,record,groups,variant,index):
    gt_free(query);gt_free(ranking);gt_free(record)
    require(set(query)==QUERY_KEYS,'Unexpected author query fields')
    n=len(query['history_item_ids'])
    require(n==len(query['history_item_titles'])==len(query['history_sids']) and n<=10,'Author history changed')
    require(variant in ('A','C') and record['rank_hint_mode']==variant,'Rank information variant changed')
    for key in ('sample_id','domain','user_id','split'):
        require(query[key]==ranking[key]==record[key],'Query/ranking/native identity differs')
    require(all(ranking[k]==query[k] for k in QUERY_KEYS),'Ranking uses a different query/history')
    sids=ranking['candidate_sids'];scores=ranking['candidate_scores'];prompt=record['prompt_candidate_item_ids']
    require(len(sids)==len(scores)==len(set(sids))==10 and
        all(isinstance(z,(int,float)) and math.isfinite(z) for z in scores) and
        all(a>=b for a,b in zip(scores,scores[1:])),'Invalid unchanged natural beam10 pool')
    require(record['candidate_unit']=='author_semantic_id_group' and record['candidate_item_ids']==sids and
        record['candidate_scores']==scores and len(prompt)==10 and set(prompt)==set(sids),'Native candidate pool differs')
    item_groups=[[item['item_id'] for item in groups[sid]] for sid in sids]
    require(ranking['candidate_item_groups']==record['candidate_sid_item_groups']==item_groups,'SID aliases lost or changed')
    ranks=[sids.index(sid)+1 for sid in prompt]
    require(record['prompt_original_ranks']==ranks and record['index']==index,'True rank/order mapping differs')
    require(record['history_start_index']==0 and record['history_available_count']==record['history_kept_count']==n,
        'Full author history was truncated')
    require(record['rank_hint_mask']==[variant=='A']*10,'A/C rank mask differs')
    candidates=[]
    for sid,rank in zip(prompt,ranks):
        item={'sid':sid,'catalog_items':groups[sid]}
        if variant=='A':item['retrieval_rank']=rank
        candidates.append(item)
    features={'history':[{'item_id':item,'sid':sid,'title':title} for item,sid,title in
        zip(query['history_item_ids'],query['history_sids'],query['history_item_titles'])],
        'candidates':candidates}
    result={key:query[key] for key in ('sample_id','domain','user_id','split')}
    result.update(schema=SCHEMA,index=index,variant=variant,features=features,
        audit={'original_candidate_sids':sids,'prompt_candidate_sids':prompt,'prompt_original_ranks':ranks,
            'original_candidate_scores':scores,'native_record_sha256':digest(record),
            'candidate_unit':'author_semantic_id_group','history_kept_count':n})
    gt_free(result);return result


def prepare(args):
    data=Path(args.data).resolve();ranked=Path(args.ranked).resolve();native=Path(args.native).resolve();out=Path(args.out).resolve()
    forbidden=[data/(s+'.jsonl') for s in ('train','validation','test')]
    forbidden += [ROOT/'runs/sidreasoner_tiger_decider_20261015/labels',
        ROOT/'data/processed/sidreasoner_domain_rl_var_k_20261016/labels',
        *(ROOT/'data/processed/sidreasoner_official_20261015/Amazon'/s for s in ('train','valid','test'))]
    blocked=install_guard(forbidden)
    require(not out.exists(),'Refusing to overwrite fixed-pool input cohort');out.mkdir(parents=True)
    dm,ds=sealed(data);nm,ns=sealed(native)
    require(dm['schema']=='sidreasoner_tiger_data_v1' and dm['gt_injection'] is False and
        dm['author_sids_unchanged'] and dm['split_rows_unchanged'],'Not the unchanged author split')
    require(nm['candidate_unit']=='author_semantic_id_group' and nm['requested_k']==10 and
        nm['rank_hint_variant']==args.variant and nm['rank_hint_gt_blind'] and
        nm['candidate_policy']=='Unchanged natural full-catalog beam-10 SID pools, including seen SIDs; no GT insertion',
        'Not the frozen natural TIGER inference cohort')
    rs=read(ranked/'COMPLETE');require(rs['status']=='PASS','Ranking incomplete')
    evidence={}
    for name in ('catalog.json','queries_'+args.split+'.jsonl'):
        expected=dm['files'][name]['sha256'];require(ds['files_sha256'][name]==expected,'Data seal/file table differs')
        evidence['data/'+name]=file_pin(data,name,expected)
    for name,expected in rs['files_sha256'].items():evidence['ranked/'+name]=file_pin(ranked,name,expected)
    evidence['native/records.jsonl']=file_pin(native,'records.jsonl',ns['files_sha256']['records.jsonl'])
    for label,directory in [('data',data),('ranked',ranked),('native',native)]:
        evidence[label+'/COMPLETE']={'path':str(directory/'COMPLETE'),'sha256':sha(directory/'COMPLETE')}
    groups=defaultdict(list)
    for item in read(data/'catalog.json'):
        require(set(item)>={'item_id','sid','title'},'Incomplete catalog item')
        groups[item['sid']].append({'item_id':item['item_id'],'title':item['title']})
    groups={sid:sorted(items,key=lambda x:x['item_id']) for sid,items in groups.items()}
    count=0;uids=[]
    with (out/'inputs.jsonl').open('w') as handle:
        streams=(rows(data/('queries_'+args.split+'.jsonl')),rows(ranked/'predictions.jsonl'),rows(native/'records.jsonl'))
        for index,(query,ranking,record) in enumerate(zip_longest(*streams)):
            require(all(x is not None for x in (query,ranking,record)),'Query/ranking/native cardinality differs')
            require(query['domain']==args.domain and query['split']==args.split and
                query['sample_id']==f'{args.domain}:{args.split}:{index:08d}','Official split/order differs')
            row=build_input(query,ranking,record,groups,args.variant,index)
            handle.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n');uids.append(row['sample_id']);count+=1
    require(count==dm['counts'][args.split]==nm['n_questions'] and len(set(uids))==count,'Author sample count changed')
    require(args.allow_smoke or count==COUNTS[args.domain][args.split],'Not the full official cohort')
    manifest={'schema':SCHEMA,'status':'PASS','domain':args.domain,'split':args.split,'variant':args.variant,
        'n_questions':count,'production_result_eligible':not args.allow_smoke,'input_sha256':sha(out/'inputs.jsonl'),
        'uids_sha256':digest(uids),'source_evidence':evidence,'forbidden_paths':blocked,'source_sha256':sha(__file__),
        'candidate_policy':'unchanged natural full-catalog beam10 SID groups; no injection or dropped misses',
        'history_policy':'exact author-provided chronological window, up to10; no augmentation or silent truncation',
        'feature_policy':'render features only; audit fields never rendered; C has no rank or retriever score',
        'score_interpretation':'generic text relevance control; slate-softmax scores are not calibrated simulator probabilities'}
    atomic(out/'manifest.json',manifest);atomic(out/'COMPLETE',{'schema':SCHEMA,'status':'PASS',
        'manifest_sha256':sha(out/'manifest.json'),'inputs_sha256':manifest['input_sha256']})
    print(json.dumps({'status':'PASS','n_questions':count,'out':str(out)}),flush=True)


def render_pairs(row):
    """Deliberately consumes only features; auxiliary true ranks cannot leak C."""
    gt_free(row);features=row['features']
    query='User interaction history, oldest to newest:\n'+'\n'.join(
        f"{i+1}. Item {item['item_id']} | SID {item['sid']} | Title: "+json.dumps(item['title'],ensure_ascii=False)
        for i,item in enumerate(features['history']))
    pairs=[]
    for candidate in features['candidates']:
        require(set(candidate)==({'sid','catalog_items','retrieval_rank'} if row['variant']=='A' else {'sid','catalog_items'}),
            'Unexpected model-visible candidate features')
        doc='SID '+candidate['sid']+' | Catalog items: '+json.dumps(candidate['catalog_items'],ensure_ascii=False)
        if row['variant']=='A':doc+=f" | TIGER retrieval rank: {candidate['retrieval_rank']} of 10"
        pairs.append((query,doc))
    require(len(pairs)==10,'Exactly ten pairwise candidate scores are required');return pairs


def qwen_ids(tokenizer,query,document,max_length):
    ids=tokenizer.encode(QWEN_PREFIX,add_special_tokens=False)
    ids+=tokenizer.encode(f'<Instruct>: {INSTRUCTION}\n<Query>: {query}\n<Document>: {document}',add_special_tokens=False)
    ids+=tokenizer.encode(QWEN_SUFFIX,add_special_tokens=False)
    require(len(ids)<=max_length,'Complete Qwen history/candidate pair exceeds fixed budget; do not truncate')
    return {'input_ids':ids,'attention_mask':[1]*len(ids)}


def bge_ids(tokenizer,query,document,max_length):
    result=tokenizer(INSTRUCTION+'\n'+query,document,add_special_tokens=True,truncation=False,padding=False)
    require(len(result['input_ids'])<=max_length,'Complete BGE history/candidate pair exceeds fixed budget; do not truncate')
    return result


def score_qwen_yes_no(logits,false_id,true_id):
    """One official two-token normalization; log-odds preserve the same ranking."""
    import torch
    selected=torch.stack((logits[...,false_id],logits[...,true_id]),dim=-1).float()
    require(bool(torch.isfinite(selected).all()),'Nonfinite Qwen yes/no logits')
    return selected[...,1]-selected[...,0],selected.softmax(-1)[...,1]


def output_record(row,scores,config_sha):
    require(len(scores)==10 and all(math.isfinite(float(v)) for v in scores),'Incomplete/nonfinite candidate scores')
    scores=list(map(float,scores));shift=max(scores);weights=[math.exp(z-shift) for z in scores];total=math.fsum(weights)
    p=[w/total for w in weights];prompt=row['audit']['prompt_candidate_sids'];natural=row['audit']['original_candidate_sids']
    require(len(natural)==len(set(natural))==len(prompt)==10 and set(prompt)==set(natural),'Natural candidate pool changed')
    by_sid=dict(zip(prompt,scores));ranked=sorted(natural,key=lambda sid:(-by_sid[sid],natural.index(sid)))
    require(set(ranked)==set(natural) and len(ranked)==10,'Reranker changed the pool')
    result={key:row[key] for key in ('sample_id','domain','user_id','split','index','variant')}
    result.update(schema=SCHEMA,config_sha256=config_sha,input_row_sha256=digest(row),
        candidate_item_ids=natural,prompt_candidate_item_ids=prompt,logits=scores,probabilities=p,
        reranked_item_ids=ranked,candidate_unit='author_semantic_id_group',
        interpretation='T1 slate-softmax relevance scores for ranking; not calibrated choice/user-response probabilities',
        test_labels_read=False,candidate_pool_unchanged=True)
    result['record_sha256']=digest(result);return result


def load_inputs(directory):
    directory=Path(directory).resolve();manifest,seal=sealed(directory)
    require(manifest['schema']==SCHEMA and seal['inputs_sha256']==manifest['input_sha256']==sha(directory/'inputs.jsonl'),
        'Changed prepared inference input')
    install_guard(manifest['forbidden_paths'])
    return manifest,list(rows(directory/'inputs.jsonl'))


def model_identity(key):
    spec=MODELS[key];directory=Path(spec['local_dir']);ready=read(directory/'DOWNLOAD_READY.json')
    require(ready['repo']==spec['repo'] and ready['revision']==spec['revision'] and ready['gated'] is False,'Wrong model revision/access')
    for name,expected in ready['files_sha256'].items():file_pin(directory,name,expected)
    return {**spec,'files_sha256':ready['files_sha256'],'download_ready_sha256':sha(directory/'DOWNLOAD_READY.json')}


def tokenizer_for(key):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(MODELS[key]['local_dir'],local_files_only=True,
        trust_remote_code=False,padding_side='left' if key=='qwen3_06b' else 'right')


def tokenize_pairs(key,tokenizer,pairs,max_length):
    function=qwen_ids if key=='qwen3_06b' else bge_ids
    return [function(tokenizer,q,d,max_length) for q,d in pairs]


def preflight(args):
    manifest,data=load_inputs(args.inputs);identity=model_identity(args.model);tokenizer=tokenizer_for(args.model)
    lengths=[]
    for row in data:
        lengths.extend(len(x['input_ids']) for x in tokenize_pairs(args.model,tokenizer,render_pairs(row),args.max_length))
    require(len(data)==manifest['n_questions'] and len(lengths)==10*len(data),'Input denominator differs')
    result={'schema':SCHEMA,'status':'PASS','model':identity,'input_manifest_sha256':sha(Path(args.inputs)/'manifest.json'),
        'n_questions':len(data),'n_pairs':len(lengths),'max_actual_pair_tokens':max(lengths),'max_length':args.max_length,
        'truncated_pairs':0,'test_labels_read':False,'source_sha256':sha(__file__)}
    require(not Path(args.output).exists(),'Refusing to overwrite preflight');atomic(args.output,result)
    print(json.dumps({k:v for k,v in result.items() if k!='model'}),flush=True)


def infer(args):
    import torch
    from transformers import AutoModelForCausalLM,AutoModelForSequenceClassification
    manifest,data=load_inputs(args.inputs)
    require(manifest['production_result_eligible'] or args.allow_smoke,'Not a production full-cohort input')
    identity=model_identity(args.model);tokenizer=tokenizer_for(args.model);out=Path(args.out).resolve()
    require(not out.exists(),'Refusing to overwrite inference output');out.mkdir(parents=True)
    pre=read(args.preflight)
    require(pre['status']=='PASS' and pre['source_sha256']==sha(__file__) and pre['model']==identity and
        pre['input_manifest_sha256']==sha(Path(args.inputs)/'manifest.json') and pre['max_length']==args.max_length,
        'Need the exact complete CPU token-budget preflight before inference')
    config={'schema':SCHEMA,'model':identity,'n_questions':manifest['n_questions'],'variant':manifest['variant'],
        'domain':manifest['domain'],'split':manifest['split'],'inputs':str(Path(args.inputs).resolve()),
        'input_manifest_sha256':sha(Path(args.inputs)/'manifest.json'),'preflight_sha256':sha(args.preflight),
        'source_sha256':sha(__file__),'max_length':args.max_length,'batch_pairs':args.batch_pairs,
        'device':args.device,'precision':'float32' if args.device=='cpu' else 'bfloat16',
        'objective':'frozen generic relevance model; no task fitting or test tuning','test_labels_read':False,
        'production_result_eligible':manifest['production_result_eligible'],'probability_calibration_claim':False}
    atomic(out/'config.json',config);config_sha=digest(config)
    klass=AutoModelForCausalLM if args.model=='qwen3_06b' else AutoModelForSequenceClassification
    dtype=torch.float32 if args.device=='cpu' else torch.bfloat16
    model=klass.from_pretrained(identity['local_dir'],local_files_only=True,trust_remote_code=False,
        torch_dtype=dtype,attn_implementation='sdpa').to(args.device).eval()
    if args.model=='qwen3_06b':
        true=tokenizer.encode('yes',add_special_tokens=False);false=tokenizer.encode('no',add_special_tokens=False)
        require(len(true)==len(false)==1 and true!=false,'Official yes/no verbalizer is not single-token')
    count=0
    with (out/'predictions.jsonl').open('w') as handle,torch.inference_mode():
        for row in data:
            pairs=tokenize_pairs(args.model,tokenizer,render_pairs(row),args.max_length);scores=[]
            for start in range(0,10,args.batch_pairs):
                batch=tokenizer.pad(pairs[start:start+args.batch_pairs],padding=True,return_tensors='pt').to(args.device)
                if args.model=='qwen3_06b':
                    # Qwen3's native final-token-only projection avoids a huge
                    # [batch,length,vocabulary] allocation; no text generation.
                    logits=model(**batch,logits_to_keep=1).logits[:,-1,:]
                    score,_=score_qwen_yes_no(logits,false[0],true[0])
                else:score=model(**batch,return_dict=True).logits.reshape(-1).float()
                scores.extend(score.cpu().tolist())
            result=output_record(row,scores,config_sha);handle.write(json.dumps(result,ensure_ascii=False,allow_nan=False)+'\n')
            handle.flush();count+=1
            if count==1 or count%500==0:
                atomic(out/'progress.json',{'n_completed':count,'n_questions':len(data),'time':datetime.now().astimezone().isoformat()})
                print(json.dumps({'n_completed':count,'n_questions':len(data),'model':args.model,'variant':manifest['variant']}),flush=True)
    require(count==manifest['n_questions'],'Full prediction cohort was not completed')
    atomic(out/'progress.json',{'n_completed':count,'n_questions':len(data),'status':'COMPLETE',
        'time':datetime.now().astimezone().isoformat()})
    atomic(out/'COMPLETE',{'schema':SCHEMA,'status':'PASS','n_questions':count,
        'production_result_eligible':manifest['production_result_eligible'],'test_labels_read':False,
        'files_sha256':{n:sha(out/n) for n in ('config.json','predictions.jsonl','progress.json')}})


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    q=sub.add_parser('prepare')
    for name in ('data','ranked','native','out'):q.add_argument('--'+name,required=True)
    q.add_argument('--domain',choices=DOMAINS,required=True);q.add_argument('--split',choices=('validation','test'),required=True)
    q.add_argument('--variant',choices=('A','C'),required=True);q.add_argument('--allow-smoke',action='store_true');q.set_defaults(func=prepare)
    for command,function in [('preflight',preflight),('infer',infer)]:
        q=sub.add_parser(command);q.add_argument('--inputs',required=True);q.add_argument('--model',choices=MODELS,required=True)
        q.add_argument('--max-length',type=int,default=8192)
        if command=='preflight':q.add_argument('--output',required=True)
        else:
            q.add_argument('--out',required=True);q.add_argument('--device',default='cuda:0');q.add_argument('--batch-pairs',type=int,default=4)
            q.add_argument('--preflight',required=True);q.add_argument('--allow-smoke',action='store_true')
        q.set_defaults(func=function)
    args=p.parse_args(argv)
    if args.command!='prepare':require(1<=args.max_length<=8192,'Fixed cross-model budget must be <=8192')
    if args.command=='infer':require(args.batch_pairs>=1,'Invalid pair batch size')
    args.func(args)


if __name__=='__main__':main()
