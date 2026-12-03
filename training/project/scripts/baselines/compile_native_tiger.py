"""Copy the sealed TIGER A/C natural SID pools into GT-free native shards.

No prompt is rendered and no tokens/candidates/history are changed. Every source
row's original uint32-LE token hash is verified before its identical IDs receive
the canonical JSON hash required by the shared CompiledShard reader. Entire
semantic-ID alias groups and the complete original natural record are retained.
"""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from compile_native_source_test import BASE,ROOT,SCHEMA,atomic,read,sha,jhash,require,now,verify_files

SOURCE_ROOT=ROOT/'data/processed/sidreasoner_domain_rl_rank_curriculum_20261018/eval'
DOMAINS=('amazon_industrial','amazon_games','amazon_office')
COUNTS={'amazon_industrial':{'validation':4532,'test':4533},
        'amazon_games':{'validation':6142,'test':6142},'amazon_office':{'validation':4866,'test':4866}}
SOURCE_FILES={'tokens':'tokens.bin','token_offsets':'token_offsets.npy','lengths':'lengths.npy',
              'slots':'slots.npy','nopts':'nopts.npy','records':'records.jsonl'}
FORBIDDEN={'gold','golds','target','target_item_id','target_rating','correct_index','label','labels','gt_injected','gt_present','_provenance'}
SOURCE_SCHEMA='sidreasoner_domain_rl_rank_curriculum_eval_v1'


def natural_row_hash(row):
    # Exact canonical() contract from amazon_natural_rerank.py, including the
    # default ASCII escaping. This is the complete original natural metadata.
    return hashlib.sha256(json.dumps(row,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def reject_gt(value):
    if isinstance(value,dict):
        require(not FORBIDDEN.intersection(value) and not any(isinstance(k,str) and k.startswith(('target_','gold_','gt_')) for k in value),
                'Supervision in original natural inference metadata')
        for x in value.values():reject_gt(x)
    elif isinstance(value,list):
        for x in value:reject_gt(x)


def original_label_paths(domain,split):
    return (ROOT/'runs/sidreasoner_tiger_decider_20261015/labels/test'/domain if split=='test' else
            ROOT/'data/processed/sidreasoner_domain_rl_var_k_20261016/labels/validation'/domain)


def propagated_guard_paths(source_root):
    # Consumer inference needs valid model/checkpoint proof files. Unlike this
    # compiler's stronger read policy, do NOT forbid whole ROOT/data or runs.
    return [str(Path(source_root).resolve()),
        *sorted({str(original_label_paths(d,s).resolve()) for d in DOMAINS for s in ('validation','test')}),
        str(BASE/'runs/data/test'),str(BASE/'runs/data/source_test'),
        *(str(ROOT/'data/processed'/n) for n in ('decider_usersim_ood4_20261009',
            'decider_rating_ood_hist50_capped10k_8k_v1','decider_rating_ood_hist50_capped10k_v1'))]


def install_guard(source_directories,out):
    sources=[Path(d).resolve() for d in source_directories];out=Path(out).resolve()
    allowed={d/name for d in sources for name in (*SOURCE_FILES.values(),'manifest.json','COMPLETE')}
    blocked=(ROOT/'data',ROOT/'runs',BASE/'runs');blocked=tuple(p.resolve() for p in blocked)
    def guard(event,args):
        if event!='open' or not args or not isinstance(args[0],(str,bytes,os.PathLike)):return
        p=Path(os.fsdecode(args[0])).resolve();mode=args[1] if len(args)>1 else None;flags=args[2] if len(args)>2 else 0
        writing=(isinstance(mode,str) and any(x in mode for x in 'wax+')) or (isinstance(flags,int) and bool(flags&(os.O_WRONLY|os.O_RDWR)))
        if writing:
            if p in allowed or (any(p.is_relative_to(d) for d in blocked) and not p.is_relative_to(out)):
                raise PermissionError('TIGER compiler cannot alter original inputs/datasets: '+str(p))
            return
        name=p.name.lower()
        if name=='labels.jsonl' or name=='golds.bin' or ('gold' in name and name.endswith('.npy')) or (p not in allowed
            and not p.is_relative_to(out) and any(p.is_relative_to(d) for d in blocked)):
            raise PermissionError('TIGER compiler forbids GT/old caches outside the selected six-file native inputs: '+str(p))
    sys.addaudithook(guard)
    return {'mechanism':'irreversible sys.addaudithook(open), exact six-file source allowlist; label names denied before allowlist',
        'allowed_native_input_paths':sorted(map(str,allowed)),'compiler_only_forbidden_roots':list(map(str,blocked)),
        'labels_read':False,'old_supervised_cache_read':False}


def load_source(directory,domain,variant,split, *, production=True):
    import numpy as np
    # The original curriculum schema is distinct from NaturalRerankDataset's
    # default schema. Use its real GT-free training=False reader unchanged.
    sys.path.insert(0,str(ROOT/'src'))
    from decider_usersim.sidreasoner_rank_curriculum_data import RankCurriculumDataset
    directory=Path(directory).resolve();strict=RankCurriculumDataset(directory,verify_hashes=True)
    manifest=read(directory/'manifest.json');complete=read(directory/'COMPLETE')
    require(manifest['schema']==SOURCE_SCHEMA and manifest['status']==complete['status']=='PASS'
        and complete['manifest_sha256']==sha(directory/'manifest.json') and set(manifest['files'])==set(SOURCE_FILES),
        'Not the sealed GT-free six-file TIGER curriculum evaluation cache')
    reject_gt(manifest)
    require(manifest['split']==split and manifest['rank_hint_variant']==manifest['rank_hint_mode']==variant
        and variant in ('A','C') and split in ('validation','test') and manifest['curriculum_epoch']==0
        and manifest['candidate_unit']=='author_semantic_id_group' and manifest['requested_k']==10
        and manifest['rank_hint_gt_blind'] is True and manifest['mask_does_not_use_gt_or_injected'] is True
        and manifest['a_native_ids_bitexact_to_source'] is True and manifest['c_native_ids_bitexact_to_source'] is True,
        'TIGER split/variant/natural SID provenance changed')
    n=int(manifest['n_questions'])
    require(n>0 and manifest['domains']=={domain:{'n_questions':n}},'Original natural domain/denominator changed')
    if production:require(n==COUNTS[domain][split],'Original full author split count changed')
    evidence={str(directory/name):sha(directory/name) for name in ('manifest.json','COMPLETE')}
    paths={}
    for name,filename in SOURCE_FILES.items():
        spec=manifest['files'][name];p=(directory/spec['file']).resolve()
        require(spec['file']==filename and p.is_relative_to(directory) and p.stat().st_size==spec['bytes']
            and sha(p)==spec['sha256']==complete['files_sha256'][filename],'Original native payload hash/path changed')
        paths[name]=p;evidence[str(p)]=spec['sha256']
    records=[json.loads(line) for line in paths['records'].open()]
    require(records==strict.records and len(strict)==len(records),'Strict original reader and derived metadata differ')
    arrays={name:np.load(paths[name],mmap_mode='r',allow_pickle=False) for name in ('token_offsets','lengths','slots','nopts')}
    tokens=np.memmap(paths['tokens'],mode='r',dtype='<u4')
    require(len(records)==n and len({r['sample_id'] for r in records})==n and len(arrays['token_offsets'])==n+1
        and all(len(arrays[k])==n for k in ('lengths','slots','nopts')) and arrays['token_offsets'][0]==0
        and arrays['token_offsets'][-1]==len(tokens) and np.array_equal(np.diff(arrays['token_offsets']),arrays['lengths'])
        and np.all(arrays['slots']==arrays['lengths']-1) and np.all(arrays['nopts']==10),'Original native array coverage differs')
    for index,r in enumerate(records):
        reject_gt(r);groups=r['candidate_sid_item_groups'];k=r['n_options'];ranks=r.get('prompt_tiger_ranks',r['prompt_original_ranks'])
        require(r['index']==index and r['sample_id']==f'{domain}:{split}:{index:08d}' and r['domain']==domain and r['split']==split
            and r['candidate_unit']=='author_semantic_id_group' and k==r['requested_k']==10
            and len(r['candidate_item_ids'])==len(set(r['candidate_item_ids']))==10
            and sorted(r['prompt_candidate_item_ids'])==sorted(r['candidate_item_ids'])
            and r['prompt_original_ranks']==[r['candidate_item_ids'].index(sid)+1 for sid in r['prompt_candidate_item_ids']]
            and sorted(ranks)==list(range(1,11)) and len(groups)==10 and all(isinstance(g,list) and g and len(set(g))==len(g) for g in groups)
            and len({item for g in groups for item in g})==sum(map(len,groups)),
            'Original natural SID aliases/prompt permutation/query changed')
        require(r['rank_hint_mode']==variant and r['rank_hint_mask']==[variant=='A']*10
            and r['history_start_index']==0 and r['history_kept_count']==r['history_available_count']<=10,
            'Original rank-mask/history contract changed')
        b,e=map(int,arrays['token_offsets'][index:index+2]);ids=tokens[b:e]
        require(0<len(ids)<=10000 and len(ids)==r['sequence_length']
            and hashlib.sha256(ids.tobytes()).hexdigest()==r['input_ids_sha256'],'Original native u4le token hash mismatch')
    return manifest,complete,records,arrays,tokens,evidence


def compile_cohort(source,out,domain,variant,split, *, production=True,isolation=None):
    import numpy as np
    source,out=Path(source).resolve(),Path(out).resolve()
    m,c,records,a,tokens,evidence=load_source(source,domain,variant,split,production=production);n=len(records)
    out.mkdir(parents=True,exist_ok=True)
    config={'schema':SCHEMA+'_tiger_original_v1','mode':'tiger_original_natural_sid_pool_noGT_copy',
        'domain':domain,'variant':variant,'split':split,'source_rows':n,'compiled_rows':n,'shards':4,
        'original_native_directory':str(source),'original_native_manifest_sha256':sha(source/'manifest.json'),
        'original_native_complete_sha256':sha(source/'COMPLETE'),'source_evidence_sha256':evidence,
        'original_native_hash_schema':'sha256_u4le','compiled_native_hash_schema':'sha256_json_compact_ids',
        'original_record_hash_schema':'sha256_canonical_json_original_natural_row_default_ascii',
        'compiler_sha256':sha(__file__),'common_sha256':sha(Path(__file__).with_name('compile_native_source_test.py')),
        'strict_reader':'decider_usersim.sidreasoner_rank_curriculum_data.RankCurriculumDataset(training=False)',
        'strict_reader_sources_sha256':{str(ROOT/'src/decider_usersim'/name):sha(ROOT/'src/decider_usersim'/name)
            for name in ('sidreasoner_rank_curriculum_data.py','amazon_natural_rerank.py','sidreasoner_domain_rl_var_k_data.py',
                         'sidreasoner_rank_training_rerank.py','sidreasoner_var_k_rerank.py')},
        'tokenizer_sha256':m['tokenizer_files_sha256']['tokenizer.json'],
        'no_rendering_or_truncation':True,'no_candidate_or_alias_or_history_changes':True,'labels_read':False,
        'isolation':isolation}
    cp=out/'config.json'
    if cp.exists():require(read(cp)==config,'Existing TIGER compiled recipe differs')
    else:atomic(cp,config)
    if (out/'COMPLETE.json').exists():
        seal=read(out/'COMPLETE.json');require(seal['config_sha256']==sha(cp) and seal['ready_sha256']==sha(out/'READY.json'),'Changed TIGER root seal')
        ready=read(out/'READY.json')
        for s in ready['shards']:
            require(sha(out/s['ready_file'])==s['ready_sha256'] and sha(out/s['complete_file'])==s['complete_sha256'],'Changed TIGER shard seals')
            verify_files(out/s['directory'],read(out/s['ready_file']))
        return ready
    shards=[]
    for shard in range(4):
        start=n*shard//4;end=n*(shard+1)//4;d=out/f'shard{shard}'
        require(not d.exists(),'Unsealed TIGER output preserved; use a fresh output revision');d.mkdir()
        offsets=[0];lengths=[];nopts=[];uid_offsets=[0]
        with (d/'tokens.bin').open('wb') as tf,(d/'uids.jsonl').open('wb') as uf:
            for index in range(start,end):
                row=records[index];b,e=map(int,a['token_offsets'][index:index+2]);ids=tokens[b:e];tf.write(ids.tobytes())
                offsets.append(offsets[-1]+len(ids));lengths.append(len(ids));nopts.append(10)
                uid={'row_uid':row['sample_id'],'id':row['sample_id'],'domain':domain,'dataset':domain,'task':'rerank',
                    'user_id':row['user_id'],'options':list(row['prompt_candidate_item_ids']),'option_values':None,'ordered':False,
                    'source_row_index':index,'native_cache_global_index':index,'original_native_index':row['index'],
                    'n_options':10,'n_tokens':len(ids),'input_row_sha256':natural_row_hash(row),
                    'native_input_ids_sha256':jhash(ids.tolist()),'original_native_u4le_sha256':row['input_ids_sha256'],
                    'original_native_metadata':row,'metadata_sanitized':{'original_native_index':row['index'],'rank_hint_mode':variant,
                        'original_native_u4le_sha256':row['input_ids_sha256'],'candidate_unit':'author_semantic_id_group'}}
                reject_gt(uid);payload=(json.dumps(uid,ensure_ascii=False,separators=(',',':'))+'\n').encode();uf.write(payload);uid_offsets.append(uid_offsets[-1]+len(payload))
        files={}
        for name,values,dtype in [('token_offsets',offsets,'<u8'),('lengths',lengths,'<u4'),('slots',[v-1 for v in lengths],'<u4'),
                                  ('nopts',nopts,'<u2'),('uid_offsets',uid_offsets,'<u8')]:
            p=d/(name+'.npy');arr=np.asarray(values,dtype=dtype);np.save(p,arr,allow_pickle=False)
            files[name]={'file':p.name,'path':str(p),'sha256':sha(p),'bytes':p.stat().st_size,'dtype':dtype,'shape':list(arr.shape),'rows':len(arr)}
        for name,fn,dtype,count in [('tokens','tokens.bin','<u4',offsets[-1]),('uids','uids.jsonl','jsonl',end-start)]:
            p=d/fn;files[name]={'file':fn,'path':str(p),'sha256':sha(p),'bytes':p.stat().st_size,'dtype':dtype,'shape':[count],'rows':count}
        ready={'schema':SCHEMA+'_shard','status':'PASS','n_questions':end-start,'shard':shard,'global_start':start,'global_end_exclusive':end,
            'files':files,'all_native_id_hashes_equal':True,'production_result_eligible':True,
            'native_input_ids_hash_schema':'sha256_json_compact_ids','original_native_u4le_all_verified':True,
            'config':config,'labels_read':False}
        atomic(d/'READY.json',ready);atomic(d/'COMPLETE.json',{'schema':SCHEMA+'_shard_seal','status':'PASS',
            'ready_sha256':sha(d/'READY.json'),'files_sha256':{v['file']:v['sha256'] for v in files.values()}})
        shards.append({'directory':d.name,'global_start':start,'global_end_exclusive':end,'n_questions':end-start,
            'ready_file':str((d/'READY.json').relative_to(out)),'ready_sha256':sha(d/'READY.json'),
            'complete_file':str((d/'COMPLETE.json').relative_to(out)),'complete_sha256':sha(d/'COMPLETE.json')})
    ready={'schema':SCHEMA,'status':'PASS','mode':config['mode'],'n_questions':n,'source_rows':n,'domains':{domain:n},
        'domain':domain,'variant':variant,'split':split,'shards':shards,'production_result_eligible':True,
        'native_input_ids_hash_schema':'sha256_json_compact_ids','all_native_id_hashes_equal':True,
        'original_native_u4le_all_verified':True,'original_native_directory':str(source),
        'original_native_manifest_sha256':config['original_native_manifest_sha256'],
        'original_native_complete_sha256':config['original_native_complete_sha256'],
        'source_evidence_sha256':evidence,'source_input_sha256':m['files']['records']['sha256'],
        'tokenizer_sha256':config['tokenizer_sha256'],'config':config,'config_sha256':sha(cp),'labels_read':False,
        'source_row_index_mapping':'unchanged original natural row index; four contiguous floor(N*s/4) intervals',
        'guard_forbidden_paths':propagated_guard_paths(source.parents[2]),'at':now()}
    atomic(out/'READY.json',ready);atomic(out/'COMPLETE.json',{'schema':SCHEMA+'_seal','status':'PASS','n_questions':n,
        'config_sha256':sha(cp),'ready_sha256':sha(out/'READY.json'),'files_sha256':{'config.json':sha(cp),'READY.json':sha(out/'READY.json'),
            **{s['ready_file']:s['ready_sha256'] for s in shards},**{s['complete_file']:s['complete_sha256'] for s in shards}}})
    return ready


def build_all(source_root=SOURCE_ROOT,out=BASE/'runs/native_tiger'):
    source_root,out=Path(source_root).resolve(),Path(out).resolve()
    directories=[source_root/v/s/d for d in DOMAINS for v in ('A','C') for s in ('validation','test')]
    isolation=install_guard(directories,out);result={}
    for domain in DOMAINS:
        for variant in ('A','C'):
            for split in ('validation','test'):
                result[f'{domain}/{variant}/{split}']=compile_cohort(source_root/variant/split/domain,out/domain/variant/split,
                    domain,variant,split,isolation=isolation)
                print(json.dumps({'domain':domain,'variant':variant,'split':split,'n_questions':result[f'{domain}/{variant}/{split}']['n_questions'],'status':'PASS'}),flush=True)
    receipt={'schema':SCHEMA+'_tiger_campaign','status':'PASS','cohorts':12,'shards':48,
        'total_cohort_questions':sum(r['n_questions'] for r in result.values()),'source_root':str(source_root),
        'cohort_ready_sha256':{k:sha(out/k/'READY.json') for k in result},'compiler_sha256':sha(__file__),'labels_read':False,'at':now()}
    if (out/'COMPLETE.json').exists():
        old=read(out/'COMPLETE.json');receipt['at']=old['at'];require(old==receipt,'Completed TIGER campaign changed')
    else:atomic(out/'COMPLETE.json',receipt)
    return receipt


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source-root',type=Path,default=SOURCE_ROOT)
    p.add_argument('--out',type=Path,default=BASE/'runs/native_tiger');a=p.parse_args();print(json.dumps(build_all(a.source_root,a.out)))
