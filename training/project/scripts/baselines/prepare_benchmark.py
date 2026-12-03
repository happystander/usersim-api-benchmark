"""Export sealed simulator inputs and separate labels; never change historical data.

Only this privileged exporter reads original gold arrays. Model adapters consume
inputs.jsonl, never labels.jsonl or source caches. Exact native visible context
is decoded without appending answer tokens. No rows are sampled or removed.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = Path('/data3/lyq/usersim_baselines_20261022/runs/data')
JOINT = ROOT / 'data/processed/decider_joint_stage1_stage2_210k_20261007'
OOD4 = ROOT / 'data/processed/decider_usersim_ood4_20261009/native/combined'
RATING = ROOT / 'data/processed/decider_rating_ood_hist50_capped10k_8k_v1'
TOKENIZER = ROOT / 'archives/l20_return_20261015/root/data/models/decider_2b_v8/tokenizer.json'
EXPECTED_TEST = {'kuairand':4000,'kuairec':4800,'mind':4000,'tenrec':2400,
                 'amazon_movies':3510,'amazon_books':2985,'google_local_2021_new_york':10000}
HISTORY_MARKERS = (
 'Prior interactions (oldest to newest):',
 "User's prior interactions (oldest to newest):",
 'Past exposures, most recent first. Each response belongs ONLY to that past video:',
 'Recent observed ratings (newest first; [UTC date, movie title, genres, rating]):',
)
FORBIDDEN_TARGET_KEYS = {'rating','label','answer_index','gold','past_response','review','review_text','feedback','click','like','follow','share','watch_ratio','watch_time'}

def require(ok, message):
    if not ok: raise ValueError(message)

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''): h.update(b)
    return h.hexdigest()

def jhash(value): return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def rows(path):
    with Path(path).open() as f:
        for line in f:
            require(bool(line.strip()),f'Blank record: {path}')
            yield json.loads(line)

def write_json(path, obj):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n')

def parse_native(text):
    require(text.startswith('Context:\n'), 'Expected native plain state_first')
    state, tail = text[len('Context:\n'):].rsplit('\n\nQuestion: ',1)
    question, tail=tail.split('\nOptions:',1)
    require(tail.endswith('\nAnswer: ('), 'Native input contains filled or changed answer slot')
    opts=tail[:-len('\nAnswer: (')]
    chunks=list(re.finditer(r'\n\(([A-J])\) ',opts))
    require(2<=len(chunks)<=10, 'Invalid native options')
    require([m.group(1) for m in chunks]==list('ABCDEFGHIJ'[:len(chunks)]),'Noncanonical options')
    options=[opts[m.end():chunks[i+1].start() if i+1<len(chunks) else len(opts)] for i,m in enumerate(chunks)]
    require(all(x.strip() for x in options), 'Empty native option')
    prefix, history = state, []
    for marker in HISTORY_MARKERS:
        if marker in state:
            before, after=state.split(marker,1)
            require(after.startswith('\n'), 'History marker boundary changed')
            prefix=before+marker;history=after[1:].split('\n')
            break
    require(prefix+'\n'+'\n'.join(history)==state if history else prefix==state,'Context reconstruction failed')
    return state,prefix,history,question,options

def safe_target(prefix, meta, domain):
    for marker in ('Candidate video: {','Candidate movie: {','Target item: {'):
        if marker in prefix:
            first=prefix.split(marker,1)[1].split('\n',1)[0]
            target=json.loads('{'+first)
            require(not FORBIDDEN_TARGET_KEYS.intersection(target),'Target feedback/review leaked')
            return target
    keys={'target_video_id':'item_id','target_news_id':'item_id','target_item_id':'item_id'}
    target={dest:meta[src] for src,dest in keys.items() if meta.get(src) is not None}
    # Unstructured candidate descriptions remain in the original prefix; metadata
    # is never fabricated to compensate for unavailable semantics (e.g. Tenrec).
    require(bool(target) or domain=='mmlu','Missing identifying target metadata')
    return target

def event_identity(domain,meta,row_uid):
    event=meta.get('target_source_id',meta.get('event_id',meta.get('target_source_row')))
    if event is None and isinstance(meta.get('source_metadata'),dict):event=meta['source_metadata'].get('target_source_row')
    if event is None:event=row_uid.rsplit('/question/',1)[0].removesuffix('/rating')
    return f'{domain}:{event}'

def make_example(text, *, row_uid, domain, task, user_id, values, ordered, label, meta, native_index, native_ids_sha256):
    state,prefix,history,question,options=parse_native(text)
    require(type(label) is int and 0<=label<len(options),'Invalid gold')
    require(values is None or len(values)==len(options),'Option semantics changed')
    partial=0
    if domain=='kuaisar':
        for line in history:
            try:json.loads(line)
            except json.JSONDecodeError:partial+=1
        require(partial<=1,'Multiple incomplete historical rows')
    timestamp=meta.get('target_timestamp',meta.get('target_time_ms'))
    if isinstance(meta.get('target'),dict):timestamp=meta['target'].get('timestamp',timestamp)
    target=safe_target(prefix,meta,domain)
    sanitized={'native_index':int(native_index),'native_input_ids_sha256':native_ids_sha256,
               'visible_context_sha256':hashlib.sha256(state.encode()).hexdigest(),
               'visible_history_count':len(history),'partial_history_lines':partial,
               'history_order':'newest_first' if domain in ('kuaisar','movielens') else 'oldest_first',
               'original_history_count':meta.get('history_original_count',meta.get('source_history_count',meta.get('history_count')))}
    inp={'row_uid':row_uid,'id':row_uid,'domain':domain,'dataset':domain,'task':task,'user_id':str(user_id),
         'question':question,'options':options,'option_values':values,'ordered':bool(ordered),
         'context_prefix':prefix,'history_lines':history,'target_item':target,'metadata_sanitized':sanitized}
    times=meta.get('history_timestamps')
    orders=meta.get('history_source_orders')
    start=int(meta.get('history_start_index',0))
    if times is not None:
        require(timestamp is not None and all(t<timestamp for t in times[start:]),'Nonpast visible history timestamp')
        proof='strict_timestamp_verified'
    elif orders is not None:
        require(all(t<meta['source_order'] for t in orders[start:]),'Nonpast history source order')
        proof='source_order_only_no_timestamps'
    elif domain in ('amazon_movies','amazon_books','google_local_2021_new_york'):
        parsed=[json.loads(line) for line in history]
        require(all(x['timestamp']<timestamp for x in parsed),'Nonpast rating history')
        require('rating' not in target,'Rating exposed on target')
        proof='strict_timestamp_verified'
    elif domain=='mind':proof='official_history_precedes_impression_no_click_timestamps_released'
    elif domain in ('kuaisar','movielens'):proof='source_metadata_past_only_contract_not_individual_timestamps_in_native_text'
    else:proof='not_temporal_task'
    provenance={'event_key':event_identity(domain,meta,row_uid),'target_timestamp':timestamp,
                'user_key':f'{domain}:{user_id}','time_prefix_key':f'{domain}:{user_id}:{timestamp}' if timestamp is not None else None,
                'history_time_proof':proof,'visible_history_sha256':jhash(history)}
    if domain=='kuaisar':
        require(meta.get('history_end_event_exclusive',meta.get('event_id',1))<=meta.get('event_id',0),'KuaiSAR target inside history event range')
        provenance['history_event_range']=[meta.get('history_start_event'),meta.get('history_end_event_exclusive')]
    if meta.get('source_order') is not None:provenance['target_source_order']=meta['source_order']
    lab={'row_uid':row_uid,'label_index':label,'n_options':len(options),'_provenance':provenance}
    return inp,lab

class Native:
    def __init__(self,path,split=None):
        self.path=Path(path);self.split=split;self.manifest=json.loads((self.path/'manifest.json').read_text())
        complete=json.loads((self.path/'COMPLETE').read_text())
        require(complete.get('manifest_sha256')==digest(self.path/'manifest.json'),'Invalid source seal')
        pre='' if split is None else split+'.'
        self.offsets=np.load(self.path/(pre+'token_offsets.npy'),mmap_mode='r',allow_pickle=False)
        self.tokens=np.memmap(self.path/(pre+'tokens.bin'),mode='r',dtype='<u4')
        self.gold=None if split is None else np.load(self.path/(pre+'golds.npy'),mmap_mode='r',allow_pickle=False)
        self.meta_offsets=None if split is None else np.load(self.path/(pre+'metadata_offsets.npy'),mmap_mode='r',allow_pickle=False)
        self.meta_file=None if split is None else (self.path/(pre+'metadata.jsonl')).open('rb')
    def ids(self,i):return self.tokens[int(self.offsets[i]):int(self.offsets[i+1])].tolist()
    def metadata(self,i):
        self.meta_file.seek(int(self.meta_offsets[i]));return json.loads(self.meta_file.readline())
    def pins(self):
        names=['manifest.json','COMPLETE']
        if self.split is None:names+=['records.jsonl','tokens.bin','token_offsets.npy']
        else:names += [f'{self.split}.{n}' for n in ['tokens.bin','token_offsets.npy','golds.npy','metadata.jsonl','metadata_offsets.npy']]
        expected=self.manifest.get('files',{}) if self.split is None else self.manifest['splits'][self.split]['files']
        byname={v.get('file',k):v for k,v in expected.items()}
        result={}
        for n in names:
            p=self.path/n;sha=digest(p);spec=byname.get(n)
            if spec:require(spec['sha256']==sha,f'Changed frozen source: {p}')
            result[str(p.resolve())]={'sha256':sha,'bytes':p.stat().st_size}
        return result

def iter_test(tokenizer,pins):
    for cache in (OOD4,RATING):
        native=Native(cache);pins.update(native.pins())
        for r in rows(cache/'records.jsonl'):
            domain=r['domain'];i=r['index'];meta=r['metadata'];values=r.get('option_values',r.get('rating_values'))
            ids=native.ids(i)
            inp,lab=make_example(tokenizer.decode(ids,skip_special_tokens=False),row_uid=r['id'],domain=domain,
                task=r.get('task','rating'),user_id=r['user_id'],values=values,ordered=r.get('ordered',True),
                label=int(r['answer_index']),meta=meta,native_index=i,native_ids_sha256=meta['input_ids_sha256'])
            if 'options' in r:require(inp['options']==r['options'],'Native and record options disagree')
            yield inp,lab

def iter_joint(split,tokenizer,pins):
    manifest=json.loads((JOINT/'manifest.json').read_text());complete=json.loads((JOINT/'COMPLETE').read_text())
    require(complete['manifest_sha256']==digest(JOINT/'manifest.json'),'Joint selection not sealed')
    spec=manifest['splits'][split];selection=JOINT/spec['file'];require(digest(selection)==spec['sha256'],'Selection changed')
    for p in (JOINT/'manifest.json',JOINT/'COMPLETE',selection):pins[str(p.resolve())]={'sha256':digest(p),'bytes':p.stat().st_size}
    sources={}
    for r in rows(selection):
        key=(r['source_cache'],r['source_split'])
        if key not in sources:
            sources[key]=Native(*key);pins.update(sources[key].pins())
        native=sources[key];i=r['source_index'];md=native.metadata(i)['metadata'];ids=native.ids(i)
        require(int(native.gold[i])==r['correct_index'],'Gold/selection mismatch')
        inp,lab=make_example(tokenizer.decode(ids,skip_special_tokens=False),row_uid=r['sample_id'],domain=r['domain'],
            task=r['action'],user_id=r['user_id'],values=r['option_values'],ordered=r['ordered'],label=r['correct_index'],
            meta=md,native_index=r['index'],native_ids_sha256=r['student_input_sha256'])
        lab['_provenance']['source_cache']=r['source_cache'];lab['_provenance']['source_index']=i
        yield inp,lab

def audit_isolation(labels_by_split):
    def values(split,key):return {r['_provenance'][key] for r in labels_by_split[split] if r['_provenance'].get(key) is not None}
    report={'status':'PASS','pairs':{},'interpretation':'Same users can legitimately recur at distinct times; user overlap alone is not label leakage. Exact question UID, target event and user-time cutoffs must not overlap across splits. Visible-history reuse is reported, not automatically rejected.'}
    for a,b in [('train','validation'),('train','test'),('validation','test')]:
        uid={r['row_uid'] for r in labels_by_split[a]} & {r['row_uid'] for r in labels_by_split[b]}
        overlap={key:len(values(a,key)&values(b,key)) for key in ['event_key','time_prefix_key','user_key','visible_history_sha256']}
        overlap['row_uid']=len(uid);report['pairs'][f'{a}__{b}']=overlap
        require(not uid and overlap['event_key']==0 and overlap['time_prefix_key']==0,f'Cross split target leakage: {a}/{b}')
    report['history_time_proofs']={s:dict(Counter(r['_provenance']['history_time_proof'] for r in rr)) for s,rr in labels_by_split.items()}
    return report

def build(out=DEFAULT_OUT, *, test_only=False):
    from tokenizers import Tokenizer
    out=Path(out).resolve();require(not (out/'COMPLETE').exists(),'Refuse to overwrite completed benchmark')
    out.mkdir(parents=True,exist_ok=True)
    tokenizer=Tokenizer.from_file(str(TOKENIZER));pins={str(TOKENIZER):{'sha256':digest(TOKENIZER),'bytes':TOKENIZER.stat().st_size}}
    manifest={'schema':'usersim_baseline_benchmark_v1','protocol':'all sealed original UIDs; exact decoded native visible contexts; GT in distinct sidecars; no filtering or sampling',
       'splits':{},'source_pins':pins,'label_schema':['row_uid','label_index','n_options','_provenance'],
       'inference_fields':['row_uid','id','domain','dataset','task','user_id','question','options','option_values','ordered','context_prefix','history_lines','target_item','metadata_sanitized'],
       'forbidden_in_model_prompts':['label_index','_provenance','target feedback','target review','sidecar labels'],
       'alpha_fixed_before_labels':1.0,'test_distribution':'Previously frozen class-balanced long-history cohorts, not natural population calibration.'}
    all_labels={};st=time.time()
    splits=['test'] if test_only else ['test','validation','train']
    for split in splits:
        directory=out/split;directory.mkdir(exist_ok=True);counts=Counter();seen=set();labs=[]
        generator=iter_test(tokenizer,pins) if split=='test' else iter_joint(split,tokenizer,pins)
        with (directory/'inputs.jsonl').open('w') as fi,(directory/'labels.jsonl').open('w') as fl:
            for n,(inp,lab) in enumerate(generator,1):
                require(inp['row_uid']==lab['row_uid'] and inp['row_uid'] not in seen,'Repeated/misaligned UID')
                seen.add(inp['row_uid']);counts[inp['domain']]+=1;labs.append(lab)
                fi.write(json.dumps(inp,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n');fl.write(json.dumps(lab,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')
                if n%5000==0:print(json.dumps({'split':split,'rows':n,'elapsed_s':round(time.time()-st)}),flush=True)
        if split=='test':require(dict(counts)==EXPECTED_TEST,'Frozen test coverage changed')
        else:require(n==(210000 if split=='train' else 4000),'Joint source coverage changed')
        all_labels[split]=labs
        manifest['splits'][split]={'rows':n,'domains':dict(counts)}
        for kind in ('inputs','labels'):
            p=directory/(kind+'.jsonl');manifest['splits'][split][kind]={'path':str(p),'sha256':digest(p),'bytes':p.stat().st_size,'rows':n}
        write_json(directory/'READY.json',manifest['splits'][split]);print(json.dumps({'split_complete':split,'rows':n,'domains':dict(counts)}),flush=True)
    audits=out.parent/'audits';audits.mkdir(exist_ok=True)
    audit={'status':'TEST_ONLY_NO_TRAIN_AUDIT'} if test_only else audit_isolation(all_labels)
    write_json(audits/'isolation.json',audit);manifest['isolation_audit']={'path':str(audits/'isolation.json'),'sha256':digest(audits/'isolation.json')}
    forbidden={str(out/'test/labels.jsonl'):digest(out/'test/labels.jsonl')}
    for p,info in pins.items():
        if str(OOD4) in p or str(RATING) in p:forbidden[p]=info['sha256']
    manifest['test_forbidden_paths']=forbidden
    manifest['training_allowlist']=[manifest['splits'][s][k]['path'] for s in ('train','validation') if s in manifest['splits'] for k in ('inputs','labels')]
    manifest['builder_sha256']=digest(__file__)
    write_json(out/'manifest.json',manifest)
    write_json(out/'COMPLETE',{'schema':'usersim_baseline_benchmark_seal_v1','manifest_sha256':digest(out/'manifest.json'),'status':'PASS' if not test_only else 'TEST_ONLY'})
    print(json.dumps({'complete':str(out),'manifest_sha256':digest(out/'manifest.json'),'elapsed_s':round(time.time()-st)}),flush=True)
    return manifest

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,default=DEFAULT_OUT);ap.add_argument('--test-only',action='store_true');args=ap.parse_args();build(args.out,test_only=args.test_only)
