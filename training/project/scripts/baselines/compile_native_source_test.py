"""Compile only sealed unlabeled inputs into the identical Decider token sequence.

Context and question/options are tokenized separately, preserving the native
single-slot state_first boundary. Every row must match its existing native ID
hash. No labels, old token caches, truncation, sampling or target substitution
are permitted. Shards are contiguous global-row intervals, never index % K.
"""
from __future__ import annotations
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
BASE=Path('/data3/lyq/usersim_baselines_20261022')
TOKENIZER=ROOT/'archives/l20_return_20261015/root/data/models/decider_2b_v8/tokenizer.json'
SCHEMA='usersim_native_unlabeled_compilation_v1'
DENIED_FIELDS={'label','labels','label_index','answer_index','gold','golds','ground_truth','_provenance'}
SANITIZED_FIELDS={'native_index','native_input_ids_sha256','visible_context_sha256','visible_history_count',
                  'partial_history_lines','history_order','original_history_count'}
OLD_CACHES=(ROOT/'data',ROOT/'runs',
    ROOT/'data/processed/decider_usersim_ood4_20261009',
    ROOT/'data/processed/decider_rating_ood_hist50_capped10k_8k_v1',
    ROOT/'data/processed/decider_rating_ood_hist50_capped10k_v1')


def require(ok,message):
    if not ok:raise ValueError(message)
def now():return datetime.now(timezone.utc).isoformat()
def jhash(x):return hashlib.sha256(json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(4<<20),b''):h.update(block)
    return h.hexdigest()
def read(path):return json.loads(Path(path).read_text())
def atomic(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+f'.tmp.{os.getpid()}')
    with tmp.open('w') as f:
        json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    tmp.replace(path)


def install_readonly_guard(inputs,ready,tokenizer,out, *, additional_read_roots=()):
    """Irreversible Python-open policy; Rust tokenizer reads only its pinned path.

    Runtime/import files are permitted. Dataset reads are restricted to the
    supplied inputs/READY and own compiled output. All label-named files and old
    caches are denied even if a future helper accidentally tries to open them.
    This enforces current Python opens, not historical or arbitrary C syscalls.
    """
    inputs,ready,tokenizer,out=(Path(p).resolve() for p in (inputs,ready,tokenizer,out))
    allowed={inputs,ready,tokenizer};extra_roots=tuple(Path(p).resolve() for p in additional_read_roots)
    blocked_roots=tuple(p.resolve() for p in (*OLD_CACHES,BASE/'runs'))
    evidence={'mechanism':'irreversible sys.addaudithook(open); Rust tokenizer receives only the hash-pinned tokenizer path',
        'allowed_input_paths':sorted(map(str,allowed)),'output_directory':str(out),
        'additional_readonly_compiled_roots':list(map(str,extra_roots)),
        'forbidden_roots':list(map(str,blocked_roots)),
        'forbidden_names':'labels.jsonl, *golds*.npy, golds.bin and answer/label sidecars',
        'heldout_labels_opened':False,'old_native_cache_opened':False}
    def guard(event,args):
        if event!='open' or not args or not isinstance(args[0],(str,bytes,os.PathLike)):return
        p=Path(os.fsdecode(args[0])).resolve()
        mode=args[1] if len(args)>1 else None;flags=args[2] if len(args)>2 else 0
        writing=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or (isinstance(flags,int) and bool(flags&(os.O_WRONLY|os.O_RDWR)))
        if writing:
            # Python/runtime temporary/import-cache files are harmless. Dataset
            # inputs and every old cache remain strictly read-only.
            if p in allowed or (any(p.is_relative_to(d) for d in blocked_roots) and not p.is_relative_to(out)):
                raise PermissionError('Native compiler forbids changing an input or historical dataset: '+str(p))
            return
        lower=p.name.lower()
        forbidden_name=(lower=='labels.jsonl' or lower in ('golds.bin','labels.npy','answers.npy') or
                        ('gold' in lower and lower.endswith('.npy')) or lower.endswith('.labels.jsonl'))
        if forbidden_name or (p not in allowed and not p.is_relative_to(out)
            and not any(p.is_relative_to(d) for d in extra_roots) and any(p.is_relative_to(d) for d in blocked_roots)):
            raise PermissionError('Native compiler forbids labels/old caches or unregistered dataset reads: '+str(p))
    sys.addaudithook(guard)
    return evidence


def visible_state(row):
    require(not DENIED_FIELDS.intersection(row),'Unlabeled input embeds a target/GT field')
    require(isinstance(row.get('row_uid'),str) and row['row_uid'],'Missing row UID')
    prefix=row.get('context_prefix');history=row.get('history_lines')
    require(isinstance(prefix,str) and isinstance(history,list) and all(isinstance(x,str) for x in history),
            'Changed visible state schema')
    state=prefix+('\n'+'\n'.join(history) if history else '')
    meta=row.get('metadata_sanitized',{})
    require(isinstance(meta,dict) and set(meta)<=SANITIZED_FIELDS,'Unexpected fields in sanitized metadata')
    require(meta.get('visible_context_sha256')==hashlib.sha256(state.encode()).hexdigest(),'Visible state text hash mismatch')
    require(meta.get('visible_history_count')==len(history),'Visible history cardinality changed')
    return state


def suffix_text(row):
    q=row.get('question');options=row.get('options')
    require(isinstance(q,str) and isinstance(options,list) and 2<=len(options)<=10
        and all(isinstance(o,str) and o for o in options),'Invalid canonical question/options')
    return '\n\nQuestion: '+q+'\nOptions:'+''.join('\n('+chr(65+i)+') '+o for i,o in enumerate(options))+'\nAnswer: ('


def encode_row(row,encode_context,encode_suffix):
    state=visible_state(row);context='Context:\n'+state;suffix=suffix_text(row)
    ids=list(encode_context(context))+list(encode_suffix(suffix));actual=jhash(ids)
    expected=row['metadata_sanitized'].get('native_input_ids_sha256')
    require(isinstance(expected,str) and len(expected)==64,'Missing original native token hash')
    if actual!=expected:
        raise NativeRoundtripError({'row_uid':row['row_uid'],'domain':row.get('domain'),'task':row.get('task'),
            'expected_native_input_ids_sha256':expected,'reconstructed_native_input_ids_sha256':actual,
            'n_tokens':len(ids),'input_row_sha256':jhash(row),
            'context_text_sha256':hashlib.sha256(context.encode()).hexdigest(),
            'suffix_text_sha256':hashlib.sha256(suffix.encode()).hexdigest(),
            'contains_unicode_replacement_character':'\ufffd' in context,
            'token_prefix':ids[:32],'token_suffix':ids[-32:]})
    require(ids and all(type(i)is int and 0<=i<2**32 for i in ids),'Token IDs do not fit uint32')
    return ids


class NativeRoundtripError(ValueError):
    def __init__(self,evidence):
        self.evidence=evidence;super().__init__('Native token hash roundtrip failed: '+evidence['row_uid'])


def verify_files(directory,obj):
    directory=Path(directory).resolve()
    for name,info in obj['files'].items():
        require(not Path(info['file']).is_absolute(),'Absolute compiled payload path')
        p=(directory/info['file']).resolve();require(p.is_relative_to(directory),'Payload path escapes compiled shard')
        require(p.is_file() and sha(p)==info['sha256'] and p.stat().st_size==info['bytes'],'Changed compiled payload: '+name)


def compile_shard(job):
    inputs=Path(job['inputs']);ready=Path(job['ready']);tokenizer=Path(job['tokenizer']);out=Path(job['out'])
    guard=install_readonly_guard(inputs,ready,tokenizer,out.parent)
    import numpy as np
    from tokenizers import Tokenizer
    import tokenizers
    expected_config={k:job[k] for k in ('input_sha256','tokenizer_sha256','source_rows','start','end','compiler_sha256')}
    require(sha(__file__)==job['compiler_sha256'] and sha(tokenizer)==job['tokenizer_sha256'],
            'Compiler/tokenizer changed before shard compilation')
    if (out/'COMPLETE.json').exists():
        sealed=read(out/'COMPLETE.json');require(sealed['status']=='PASS','Compiled shard not PASS')
        require(sealed['config']==expected_config,'Changed compiled shard recipe');manifest=read(out/'READY.json')
        require(sealed['ready_sha256']==sha(out/'READY.json'),'Changed shard READY');verify_files(out,manifest);return manifest
    require(not out.exists(),'Unsealed shard output exists; retain it for diagnosis and use a new output path')
    out.mkdir(parents=True);atomic(out/'config.json',expected_config)
    offsets=np.load(Path(job['index_path']),allow_pickle=False,mmap_mode='r')
    fast=Tokenizer.from_file(str(tokenizer))
    @lru_cache(maxsize=16)
    def context_encode(text):return tuple(fast.encode(text,add_special_tokens=False).ids)
    @lru_cache(maxsize=64)
    def question_encode(text):return tuple(fast.encode(text,add_special_tokens=False).ids)
    token_offsets=[0];uid_offsets=[0];lengths=[];nopts=[];slots=[];domains=Counter();tasks=Counter();seen=set()
    try:
        with inputs.open('rb') as source,(out/'tokens.bin').open('wb') as tf,(out/'uids.jsonl').open('wb') as uf:
            source.seek(int(offsets[job['start']]))
            for global_index in range(job['start'],job['end']):
                raw=source.readline();require(raw,'Unexpected EOF inside fixed shard');row=json.loads(raw)
                uid=row['row_uid'];require(uid not in seen,'Duplicate UID within shard');seen.add(uid)
                ids=encode_row(row,context_encode,question_encode)
                payload=np.asarray(ids,dtype='<u4').tobytes();tf.write(payload)
                token_offsets.append(token_offsets[-1]+len(ids));lengths.append(len(ids));slots.append(len(ids)-1);nopts.append(len(row['options']))
                domains[row['domain']]+=1;tasks[row['domain']+'/'+row['task']]+=1
                info={k:row[k] for k in ('row_uid','id','domain','dataset','task','user_id','options','option_values','ordered','metadata_sanitized')}
                info.update(source_row_index=global_index,n_options=len(row['options']),n_tokens=len(ids),
                    native_input_ids_sha256=row['metadata_sanitized']['native_input_ids_sha256'],
                    input_row_sha256=jhash(row),source_raw_line_sha256=hashlib.sha256(raw).hexdigest())
                data=(json.dumps(info,ensure_ascii=False,separators=(',',':'))+'\n').encode();uf.write(data);uid_offsets.append(uid_offsets[-1]+len(data))
                if len(lengths)%5000==0:print(json.dumps({'shard':job['shard'],'verified_rows':len(lengths),'global_index':global_index}),flush=True)
            for handle in (tf,uf):handle.flush();os.fsync(handle.fileno())
    except Exception as exc:
        evidence={'schema':SCHEMA+'_failure','status':'FAIL','config':expected_config,'at':now(),
            'error_type':type(exc).__name__,'error':str(exc),'verified_rows_before_failure':len(lengths),
            'source_row_index':global_index if 'global_index' in locals() else job['start'],
            'row':row if 'row' in locals() else None,'roundtrip':getattr(exc,'evidence',None),
            'no_rows_dropped_or_corrected':True,'labels_read':False}
        atomic(out/'FAILURE.json',evidence);return evidence
    arrays={'token_offsets':(token_offsets,'<u8'),'lengths':(lengths,'<u4'),'slots':(slots,'<u4'),
            'nopts':(nopts,'<u2'),'uid_offsets':(uid_offsets,'<u8')};files={}
    for name,(values,dtype) in arrays.items():
        p=out/(name+'.npy');a=np.asarray(values,dtype=dtype);np.save(p,a,allow_pickle=False)
        files[name]={'file':p.name,'path':str(p),'sha256':sha(p),'bytes':p.stat().st_size,'dtype':dtype,'shape':list(a.shape),'rows':len(values)}
    for name,dtype,shape,count in [('tokens','<u4',[token_offsets[-1]],token_offsets[-1]),('uids','jsonl',[len(lengths)],len(lengths))]:
        p=out/('tokens.bin' if name=='tokens' else 'uids.jsonl')
        files[name]={'file':p.name,'path':str(p),'sha256':sha(p),'bytes':p.stat().st_size,'dtype':dtype,'shape':shape,'rows':count}
    result={'schema':SCHEMA+'_shard','status':'PASS','shard':job['shard'],'n_questions':len(lengths),
        'global_index_rule':'contiguous [start,end) rows in original inputs.jsonl order',
        'global_start':job['start'],'global_end_exclusive':job['end'],'config':expected_config,
        'domains':dict(domains),'tasks':dict(tasks),'files':files,'all_native_id_hashes_equal':True,
        'isolation':guard,'tokenizers_version':tokenizers.__version__,'numpy_version':np.__version__,
        'production_result_eligible':job['production_result_eligible'],
        'label_arrays':'absent; inference must supply constant dummy golds only','at':now()}
    atomic(out/'READY.json',result);atomic(out/'COMPLETE.json',{'schema':SCHEMA+'_shard_seal','status':'PASS',
        'config':expected_config,'ready_sha256':sha(out/'READY.json'),'files_sha256':{v['file']:v['sha256'] for v in files.values()}})
    return result


def build(inputs,tokenizer,out, *, workers=4,compatibility_rows=None):
    inputs,tokenizer,out=(Path(p).resolve() for p in (inputs,tokenizer,out));ready=inputs.parent/'READY.json'
    require(inputs.name=='inputs.jsonl' and tokenizer.name=='tokenizer.json','Only canonical unlabeled inputs and tokenizer.json are accepted')
    require(1<=workers<=4,'CPU workers must be between1 and4')
    if compatibility_rows is not None:
        require(inputs.parent.name=='validation' and compatibility_rows==3,
                'Only the separate first3-row validation compatibility check may use a limit; test compilation must be complete')
    isolation=install_readonly_guard(inputs,ready,tokenizer,out)
    import numpy as np
    spec=read(ready); inp=spec['inputs'];require(Path(inp['path']).resolve()==inputs,'READY points to another input')
    require(inp['bytes']==inputs.stat().st_size,'Unsealed source input size');out.mkdir(parents=True,exist_ok=True)
    compiler_sha=sha(__file__);tokenizer_sha=sha(tokenizer);expected_n=int(spec['rows'])
    require(expected_n>0,'Empty source input is not a benchmark')
    offsets=[0];h=hashlib.sha256()
    with inputs.open('rb') as source:
        for raw in source:
            require(raw.strip(),'Blank source row');h.update(raw);offsets.append(offsets[-1]+len(raw))
    require(h.hexdigest()==inp['sha256'],'Sealed input hash changed')
    require(len(offsets)==expected_n+1 and inp['rows']==expected_n,'Sealed input row count changed')
    selected_n=compatibility_rows or expected_n
    config={'schema':SCHEMA+'_config','inputs':str(inputs),'input_ready':str(ready),'input_ready_sha256':sha(ready),
        'input_sha256':h.hexdigest(),'source_rows':expected_n,'compiled_rows':selected_n,'tokenizer':str(tokenizer),
        'tokenizer_sha256':tokenizer_sha,'compiler_sha256':compiler_sha,'workers':min(workers,selected_n),
        'mode':'validation_first3_compatibility' if compatibility_rows else 'complete_fixed_source_test',
        'global_index_rule':'contiguous [floor(N*s/K),floor(N*(s+1)/K)); no modulo reassignment',
        'renderer':'encode(Context:\\n + original visible state) + encode(native question/options/empty answer slot); no truncation',
        'labels_read':False,'isolation':isolation}
    cp=out/'config.json'
    if cp.exists():require(read(cp)==config,'Existing compiler output has a different recipe')
    else:atomic(cp,config)
    if (out/'COMPLETE.json').exists():
        complete=read(out/'COMPLETE.json');require(complete['status']=='PASS' and complete['config_sha256']==sha(cp),'Changed compiled root recipe')
        manifest=read(out/'READY.json');require(complete['ready_sha256']==sha(out/'READY.json'),'Changed compiled root READY')
        for shard in manifest['shards']:
            require(sha(out/shard['ready_file'])==shard['ready_sha256'],'Changed compiled shard READY')
            verify_files(out/shard['directory'],read(out/shard['ready_file']))
        return manifest
    index=out/'input_line_offsets.npy'
    if not index.exists():np.save(index,np.asarray(offsets,dtype='<u8'),allow_pickle=False)
    else:require(np.array_equal(np.load(index,allow_pickle=False),offsets),'Changed source row offset index')
    jobs=[];count=config['workers']
    for s in range(count):
        start=selected_n*s//count;end=selected_n*(s+1)//count
        jobs.append({'inputs':str(inputs),'ready':str(ready),'tokenizer':str(tokenizer),'out':str(out/f'shard{s}'),
            'shard':s,'input_sha256':config['input_sha256'],'tokenizer_sha256':tokenizer_sha,
            'source_rows':expected_n,'start':start,'end':end,'compiler_sha256':compiler_sha,'index_path':str(index),
            'production_result_eligible':compatibility_rows is None})
    results=[]
    if count==1:results=[compile_shard(jobs[0])]
    else:
        with ProcessPoolExecutor(max_workers=count,mp_context=multiprocessing.get_context('spawn')) as pool:
            future={pool.submit(compile_shard,j):j['shard'] for j in jobs}
            for result in as_completed(future):results.append(result.result())
    failures=[r for r in results if r.get('status')!='PASS']
    if failures:
        failure={'schema':SCHEMA+'_failure','status':'FAIL','at':now(),'config_sha256':sha(cp),
            'failed_shards':failures,'complete_source_count':expected_n,'no_rows_dropped_or_corrected':True,'labels_read':False}
        atomic(out/'FAILURE.json',failure);raise ValueError('Native compilation failed; evidence retained at '+str(out/'FAILURE.json'))
    results.sort(key=lambda r:r['shard']);seen=set();domains=Counter();tasks=Counter();next_index=0;shards=[]
    for result in results:
        directory=out/f"shard{result['shard']}";require(result['global_start']==next_index,'Shard intervals do not form an exact partition')
        next_index=result['global_end_exclusive'];verify_files(directory,result)
        with (directory/'uids.jsonl').open() as f:
            for raw in f:
                r=json.loads(raw);require(r['row_uid'] not in seen,'Cross-shard UID duplicate');seen.add(r['row_uid'])
        domains.update(result['domains']);tasks.update(result['tasks'])
        shards.append({'directory':directory.name,'global_start':result['global_start'],'global_end_exclusive':next_index,
            'n_questions':result['n_questions'],'ready_file':str((directory/'READY.json').relative_to(out)),
            'ready_sha256':sha(directory/'READY.json'),'complete_file':str((directory/'COMPLETE.json').relative_to(out)),
            'complete_sha256':sha(directory/'COMPLETE.json')})
    require(next_index==selected_n and len(seen)==selected_n,'Compiled UID denominator differs from fixed source')
    if compatibility_rows is None and isinstance(spec.get('domains'),dict):require(dict(domains)==spec['domains'],'Full source domain coverage differs')
    manifest={'schema':SCHEMA,'status':'PASS','n_questions':selected_n,'source_rows':expected_n,'domains':dict(domains),'tasks':dict(tasks),
        'production_result_eligible':compatibility_rows is None,'mode':config['mode'],
        'config':config,'config_sha256':sha(cp),'source_input_sha256':config['input_sha256'],
        'source_input_ready_sha256':config['input_ready_sha256'],'tokenizer_sha256':tokenizer_sha,
        'source_row_index_mapping':'uids.jsonl source_row_index = zero-based original inputs.jsonl row; each shard contiguous',
        'shards':shards,'all_native_id_hashes_equal':True,'labels_read':False,'isolation':isolation,
        'guard_forbidden_paths':[str(inputs.parent/'labels.jsonl'),str(inputs.parent/'kuaisar/labels.jsonl'),
            str(inputs.parent/'movielens/labels.jsonl'),*map(str,OLD_CACHES)],
        'at':now()}
    atomic(out/'READY.json',manifest);atomic(out/'COMPLETE.json',{'schema':SCHEMA+'_seal','status':'PASS',
        'n_questions':selected_n,'config_sha256':sha(cp),'ready_sha256':sha(out/'READY.json'),
        'files_sha256':{'config.json':sha(cp),'READY.json':sha(out/'READY.json'),'input_line_offsets.npy':sha(index),
                        **{s['complete_file']:s['complete_sha256'] for s in shards},
                        **{s['ready_file']:s['ready_sha256'] for s in shards}}})
    return manifest


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--inputs',type=Path,default=BASE/'runs/data/source_test/inputs.jsonl')
    ap.add_argument('--tokenizer',type=Path,default=TOKENIZER)
    ap.add_argument('--out',type=Path,default=BASE/'runs/native_source_test')
    ap.add_argument('--workers',type=int,default=4);ap.add_argument('--compatibility-rows',type=int)
    a=ap.parse_args(argv);r=build(a.inputs,a.tokenizer,a.out,workers=a.workers,compatibility_rows=a.compatibility_rows)
    print(json.dumps({'status':r['status'],'n_questions':r['n_questions'],'out':str(a.out)}),flush=True)


if __name__=='__main__':main()
