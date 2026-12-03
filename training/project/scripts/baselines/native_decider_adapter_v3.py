#!/usr/bin/env python3
"""Input-only native Decider scoring on sealed source-domain compiled shards.

No GT arrays or test sidecars are accepted. Upstream collate receives golds=[0]
solely to satisfy its structural API; only the five GT-independent slot inputs
are passed to the frozen native forward. Canonical options, T=1, no calibration.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
BASE=Path('/data3/lyq/usersim_baselines_20261022')
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'src'),str(ROOT/'vendor/decider')]
import numpy as np
import torch
import evaluate_decider_benchmarks as common

SCHEMA='native_decider_input_only_usersim_v3_exact_model_and_legacy_config_allowlist'
RECORD_SCHEMA='conditional_usersim_baseline_prediction_v1'
POLICIES=('base','sft4375','joint_rl4')
SOURCES=('scripts/baselines/native_decider_adapter.py','scripts/baselines/native_decider_adapter_v2.py','scripts/baselines/native_decider_adapter_v3.py','scripts/evaluate_decider_benchmarks.py',
    'src/decider_usersim/runtime.py','vendor/decider/decider/model.py','vendor/decider/decider/prompt.py')
FORWARD_KEYS=('input_ids','attention_mask','slot_idx','slot_batch','nopts')
ARRAYS={'token_offsets':np.dtype('<u8'),'lengths':np.dtype('<u4'),
    'slots':np.dtype('<u4'),'nopts':np.dtype('<u2'),'uid_offsets':np.dtype('<u8')}
FILES={'tokens.bin','uids.jsonl',*(key+'.npy' for key in ARRAYS)}
FORBIDDEN_META={'gold','golds','label','labels','label_index','answer_index','ground_truth','target_rating','target_feedback'}
MODEL_PINS={'sft4375':{'step':4375,'epoch':1,'adapter_model.safetensors':'74e66777775fc1b3c811a7564dc46b6481170b6c3075392576d78d5e473051be'},
    'joint_rl4':{'step':10360,'epoch':4,'adapter_model.safetensors':'94cad9a662e6dd5225d3cde8d85d32f3e25a0bb4e28e464be6538681a9d59014'}}
SFT_FILES={'adapter_model.safetensors':MODEL_PINS['sft4375']['adapter_model.safetensors'],
    'adapter_config.json':'fa4ef396ebdc03806418d12b43237170db62de96cc0132ae7203a3d155fcf5ae',
    'run_config.json':'589d034f3f9ee6d1eac010f3f67aa51ce1642f69476a069433b227def28feac0',
    'progress.json':'ee3569e423dbe602035377a8f4cacb9fed25433384cf364e5b33c932629b9c48',
    'COMPLETE':'e4b94d5cdf17817fa96cbbc72f306d1ce3e2ba7710490daba93a2361fd9163eb'}
CPU_RECEIPT_SHA256='03614328c2081aaf2da6a8f60b58fa762287d4134b3ff60fa9331fab859212ed'
_APPROVED_FILES=None
_LEGACY_ALIAS_PROOFS={}


def require(ok,message):
    if not ok:raise ValueError(message)
def read(path):return json.loads(Path(path).read_text())
def sha(path):return common.digest(path)
def digest(value):return common.json_hash(value)
def atomic(path,value):return common.atomic_json(path,value)
def source_identity():return {name:sha(ROOT/name) for name in SOURCES}


def reject_gt(value):
    if isinstance(value,dict):
        require(not FORBIDDEN_META.intersection(value),'GT in compiled UID metadata')
        for child in value.values():reject_gt(child)
    elif isinstance(value,list):
        for child in value:reject_gt(child)


def legacy_base_config_alias(base,adapter):
    """Approve one local PEFT metadata alias from a hash-pinned adapter config.

    PEFT's unchanged automatic embedding audit consults this saved historical
    path, even when the actual base was loaded from an identical archived copy.
    This is an exact config file approval, never a directory/model substitution.
    """
    directory=Path(adapter['path']).resolve();config_path=directory/'adapter_config.json'
    expected_adapter=adapter['files_sha256']['adapter_config.json']
    require(sha(config_path)==expected_adapter,'Legacy alias adapter config pin differs')
    config=read(config_path);name=config.get('base_model_name_or_path')
    require(isinstance(name,str) and name and Path(name).is_absolute(),
            'Legacy PEFT config alias must be an absolute local model directory')
    alias=(Path(name)/'config.json').resolve();canonical=(Path(base['path'])/'config.json').resolve()
    expected_base=base['files_sha256']['config.json']
    require(canonical.is_file() and sha(canonical)==expected_base,'Canonical base config pin differs')
    require(alias.is_file() and sha(alias)==expected_base,'Legacy PEFT config alias differs from pinned base config')
    return {'adapter_config':str(config_path),'adapter_config_sha256':expected_adapter,
            'canonical_base_config':str(canonical),'legacy_base_config':str(alias),
            'config_sha256':expected_base,'scope':'exact config metadata only; no parent directory permission'}


def approved_model_files():
    """Only exact, previously CPU-verified model/provenance payloads may pass.

    Neither a checkpoint parent nor a historical run directory is allowlisted.
    The immutable receipt binds the original three policies before any test
    prediction. Full checkpoint COMPLETE payload lists are themselves hashed
    by that receipt. Sidecars and gold arrays always lose to the deny rule.
    """
    global _APPROVED_FILES
    if _APPROVED_FILES is not None:return _APPROVED_FILES
    path=BASE/'runs/native_decider_cpu_validation/CPU_READY.json'
    require(sha(path)==CPU_RECEIPT_SHA256,'Fixed CPU model receipt changed')
    receipt=read(path);probe_spec=receipt['real_data_and_weights_probe'];probe_path=Path(probe_spec['path']).resolve()
    require(sha(probe_path)==probe_spec['sha256'],'Fixed CPU identity probe changed')
    probe=read(probe_path);allowed={}
    def add(path,expected):
        path=Path(path).resolve();require(path.is_file() and sha(path)==expected,'Approved exact model/provenance payload changed: '+str(path))
        require(str(path) not in allowed or allowed[str(path)]==expected,'Conflicting exact file approvals')
        allowed[str(path)]=expected
    for policy in POLICIES:
        identity=probe['models'][policy];base=identity['base'];reference=identity['reference']
        for name,expected in base['files_sha256'].items():add(Path(base['path'])/name,expected)
        for prefix in ('registry','historical_config'):add(reference[prefix],reference[prefix+'_sha256'])
        if identity['adapter']:
            adapter=identity['adapter'];directory=Path(adapter['path'])
            for name,expected in adapter['files_sha256'].items():add(directory/name,expected)
            for name,expected in read(directory/'COMPLETE').get('files_sha256',{}).items():
                file=(directory/name).resolve();require(file.is_relative_to(directory),'Approved checkpoint path escapes')
                add(file,expected)
            proof=legacy_base_config_alias(base,adapter)
            add(proof['legacy_base_config'],proof['config_sha256'])
            _LEGACY_ALIAS_PROOFS[policy]=proof
    _APPROVED_FILES=allowed;return allowed


def guard_policy(extra,approved):
    roots=[BASE/'runs/data/test',BASE/'runs/data/source_test',BASE/'runs/data/source_test_main30000',
        ROOT/'data/processed/decider_usersim_ood4_20261009',
        ROOT/'data/processed/decider_rating_ood_hist50_capped10k_8k_v1',
        ROOT/'data/processed/decider_rating_ood_hist50_capped10k_v1']
    files=[BASE/'runs/data/source_test/labels.jsonl',
        *(BASE/'runs/data/source_test'/domain/'labels.jsonl' for domain in ('kuaisar','movielens'))]
    blocked=tuple(sorted({str(Path(p).resolve()) for p in [*roots,*files,*extra]}))
    def guard(event,args):
        if event=='open' and args and isinstance(args[0],(str,bytes,os.PathLike)):
            path=str(Path(os.fsdecode(args[0])).resolve())
            filename=Path(path).name
            # An exact model whitelist cannot override any GT filename.
            denied_name=filename=='labels.jsonl' or filename=='golds.bin' or ('gold' in filename and filename.endswith('.npy'))
            if denied_name or (any(path==p or path.startswith(p+os.sep) for p in blocked) and path not in approved):
                raise PermissionError('Native Decider adapter forbids GT access: '+path)
    return guard,list(blocked)


def install_gt_guard(extra=()):
    guard,blocked=guard_policy(extra,approved_model_files())
    sys.addaudithook(guard);return blocked


def sealed_manifest(directory):
    directory=Path(directory).resolve();ready=read(directory/'READY.json');complete=read(directory/'COMPLETE.json')
    require(ready.get('status') in ('PASS','READY','COMPLETE') and complete.get('status') in ('PASS','COMPLETE'),
        'Compiled input shard is not READY/COMPLETE')
    # The compiler can pin READY directly or through its manifest. No source GT
    # mentioned in these descriptors is opened or hashed by this adapter.
    pins=complete.get('files_sha256',{})
    if 'READY.json' in pins:require(sha(directory/'READY.json')==pins['READY.json'],'Changed compiled READY')
    elif complete.get('ready_sha256'):require(sha(directory/'READY.json')==complete['ready_sha256'],'Changed compiled READY')
    elif complete.get('manifest_sha256'):
        require(sha(directory/'manifest.json')==complete['manifest_sha256'],'Changed compiled manifest')
        manifest=read(directory/'manifest.json')
        require(manifest==ready or manifest.get('ready_sha256')==sha(directory/'READY.json'),
            'Compiled READY is not bound by manifest')
    else:raise ValueError('Compiled completion seal does not bind READY')
    return ready,complete


def table_from_ready(ready,complete):
    table={}
    for name,entry in ready.get('files',{}).items():
        require(isinstance(entry,dict),'Invalid compiled file descriptor')
        filename=entry.get('file',entry.get('filename',name))
        table[filename]=entry
    for filename,expected in complete.get('files_sha256',{}).items():
        if filename in FILES:table.setdefault(filename,{'sha256':expected})
    require(set(table)==FILES,'Compiled input payload must be exactly GT-free native arrays plus UID metadata')
    return table


class CompiledShard:
    """Already partitioned compiler shard; never repartition rows by modulo."""
    def __init__(self,root,shard_index):
        self.root=Path(root).resolve();self.path=self.root/f'shard{shard_index}'
        self.root_ready,self.root_complete=sealed_manifest(self.root)
        self.ready,self.complete=sealed_manifest(self.path)
        require(self.root_ready.get('labels_read') is False and
            self.root_ready.get('all_native_id_hashes_equal') is True and
            self.ready.get('all_native_id_hashes_equal') is True,
            'Compiler did not certify label-free exact native IDs')
        require(type(self.root_ready.get('production_result_eligible')) is bool,
            'Compiler must explicitly declare production eligibility')
        self.hash_schema=self.root_ready.get('native_input_ids_hash_schema','sha256_json_compact_ids')
        require(self.hash_schema in ('sha256_json_compact_ids','sha256_u4le'),
            'Unrecognized whole-cache native IDs hash schema')
        require(self.hash_schema!='sha256_u4le' or self.root_ready['production_result_eligible'] is False,
            'Compatibility u4le native hash cache is not production eligible')
        install_gt_guard(self.root_ready.get('guard_forbidden_paths',self.root_ready.get('forbidden_paths',[])))
        for name,expected in self.root_complete.get('files_sha256',{}).items():
            path=(self.root/name).resolve();require(path.is_relative_to(self.root) and sha(path)==expected,
                'Changed compiled root payload: '+name)
        entries=self.root_ready['shards'];require(0<=shard_index<len(entries),'Compiled shard index out of range')
        start=0
        for index,entry in enumerate(entries):
            require(entry['directory']==f'shard{index}' and entry['global_start']==start and
                entry['global_end_exclusive']-start==entry['n_questions'],'Compiler root shard partition differs')
            start=entry['global_end_exclusive']
        require(start==self.root_ready['n_questions'],'Compiler root does not cover full registered cohort')
        assigned=entries[shard_index]
        require(sha(self.root/assigned['ready_file'])==assigned['ready_sha256'] and
            sha(self.root/assigned['complete_file'])==assigned['complete_sha256'] and
            self.ready['global_start']==assigned['global_start'] and
            self.ready['global_end_exclusive']==assigned['global_end_exclusive'],
            'Compiler root/assigned shard identity differs')
        table=table_from_ready(self.ready,self.complete)
        self.file_identity={}
        for name,entry in table.items():
            path=(self.path/name).resolve();require(path.is_relative_to(self.path),'Compiled payload path escape')
            require(sha(path)==entry['sha256'],'Changed compiled native payload: '+name)
            if 'bytes' in entry:require(path.stat().st_size==entry['bytes'],'Compiled payload size differs')
            self.file_identity[name]={'sha256':entry['sha256'],'bytes':path.stat().st_size}
        self.arrays={key:np.load(self.path/(key+'.npy'),mmap_mode='r',allow_pickle=False) for key in ARRAYS}
        for key,expected in ARRAYS.items():require(self.arrays[key].dtype==expected and self.arrays[key].ndim==1,
            'Compiled native array dtype/shape differs: '+key)
        self.tokens=np.memmap(self.path/'tokens.bin',mode='r',dtype='<u4')
        self.metas=[];actual_uid_offsets=[0]
        with (self.path/'uids.jsonl').open('rb') as f:
            for line in f:
                meta=json.loads(line);reject_gt(meta)
                self.metas.append(meta);actual_uid_offsets.append(actual_uid_offsets[-1]+len(line))
        self.n=len(self.metas);a=self.arrays
        require(self.n>0 and len({m['row_uid'] for m in self.metas})==self.n,'Empty or duplicate native UID cohort')
        require(self.n==assigned['n_questions']==self.ready['n_questions'],'Assigned native denominator differs')
        require(len(a['token_offsets'])==len(a['uid_offsets'])==self.n+1 and
            all(len(a[k])==self.n for k in ('lengths','slots','nopts')),'Compiled array cardinality differs')
        require(a['token_offsets'][0]==a['uid_offsets'][0]==0 and a['token_offsets'][-1]==len(self.tokens) and
            a['uid_offsets'][-1]==(self.path/'uids.jsonl').stat().st_size,'Compiled offsets do not cover exact payload')
        require(np.array_equal(a['uid_offsets'],actual_uid_offsets),'UID offsets do not match complete JSON lines')
        require(np.array_equal(np.diff(a['token_offsets']),a['lengths']) and
            np.all(a['lengths']>0) and np.array_equal(a['slots'],a['lengths']-1) and
            np.all((a['nopts']>=2)&(a['nopts']<=26)),'Native slot/length/K contract differs')
        require(all(int(m['n_tokens'])==int(a['lengths'][i]) and int(m['n_options'])==int(a['nopts'][i]) and
            len(m['options'])==int(a['nopts'][i]) for i,m in enumerate(self.metas)),'Native metadata/array mismatch')
        positions=[m['source_row_index'] for m in self.metas]
        require(all(type(i) is int and i>=0 for i in positions) and len(set(positions))==self.n,
            'Duplicate/invalid original source row index')
        cache_positions=[m.get('native_cache_global_index',m['source_row_index']) for m in self.metas]
        require(cache_positions==list(range(assigned['global_start'],assigned['global_end_exclusive'])),
            'Compiler cache global indices differ from assigned range')
        self.identity={'compiled_root':str(self.root),'shard_index':shard_index,'shard_ready_sha256':sha(self.path/'READY.json'),
            'root_ready_sha256':sha(self.root/'READY.json'),'root_complete_sha256':sha(self.root/'COMPLETE.json'),
            'payloads':self.file_identity,'assigned_rows':self.n,'assigned_uids_sha256':digest([m['row_uid'] for m in self.metas]),
            'source_row_indices_sha256':digest(positions),'cohort_rows':self.root_ready['n_questions'],
            'native_input_ids_hash_schema':self.hash_schema,
            'original_source_rows':self.root_ready.get('source_rows'),'assigned_start':assigned['global_start'],
            'assigned_end_exclusive':assigned['global_end_exclusive'],
            'partition':'compiler supplied shard; cache global index distinct from original source row; no adapter repartition'}

    def item(self,index):
        a=self.arrays;meta=self.metas[index];lo,hi=map(int,a['token_offsets'][index:index+2]);ids=self.tokens[lo:hi].tolist()
        expected=digest(ids) if self.hash_schema=='sha256_json_compact_ids' else hashlib.sha256(np.asarray(ids,dtype='<u4').tobytes()).hexdigest()
        require(expected==meta['native_input_ids_sha256'],'Native token IDs differ from canonical compiler hash')
        if 'compiled_native_json_ids_sha256' in meta:
            require(digest(ids)==meta['compiled_native_json_ids_sha256'],'Compiled native JSON ID hash differs')
        return {'ids':ids,'slots':[int(a['slots'][index])],'nopts':[int(a['nopts'][index])],
            'golds':[0],'task':meta['task'],'ex_id':meta['row_uid']}


def resolve_policy(policy,reference_root=BASE/'runs/reference_models'):
    require(policy in POLICIES,'Unknown fixed policy')
    name='joint_rl4' if policy=='joint_rl4' else 'sft4375'
    directory=Path(reference_root)/name;ref=read(directory/'run_config.json');seal=read(directory/'COMPLETE')
    require(seal['run_config_sha256']==sha(directory/'run_config.json'),'Changed historical reference registry')
    configs=[(Path(path),entry) for path,entry in ref['sources'].items() if path.endswith('/rating/run_config.json')]
    require(len(configs)==1,'Ambiguous historical source model config')
    old_path,pin=configs[0];require(sha(old_path)==pin['sha256'],'Changed historical source model config')
    old=read(old_path);model=old.get('model',old.get('base',{}).get('path'))
    adapter=None if policy=='base' else ref['stages']['rating']['adapter']
    if isinstance(adapter,dict):adapter=adapter['path']
    require(model is not None and (policy=='base' or adapter),'Historical model path missing')
    evidence={'registry':str(directory/'run_config.json'),'registry_sha256':sha(directory/'run_config.json'),
        'historical_config':str(old_path),'historical_config_sha256':sha(old_path)}
    return Path(model).resolve(),Path(adapter).resolve() if adapter else None,evidence


def adapter_identity(path,policy,base):
    if policy=='base':require(path is None,'Base policy must have no adapter');return None
    from safetensors import safe_open
    path=Path(path).resolve();seal=read(path/'COMPLETE');cfg=read(path/'run_config.json');progress=read(path/'progress.json')
    if policy=='sft4375':
        for name,expected in SFT_FILES.items():require(sha(path/name)==expected,'Changed fixed SFT identity: '+name)
    if 'files_sha256' not in seal:
        require(policy=='sft4375' and seal['adapter_sha256']==SFT_FILES['adapter_model.safetensors'] and
            seal['run_config_sha256']==SFT_FILES['run_config.json'],'Invalid legacy SFT completion seal')
    for name,expected in seal.get('files_sha256',{}).items():
        file=(path/name).resolve();require(file.is_relative_to(path) and sha(file)==expected,'Changed sealed adapter: '+name)
    pin=MODEL_PINS[policy]
    require(progress['update']==pin['step'] and progress['epoch']==pin['epoch'] and progress.get('epoch_endpoint') is True,
        'Wrong fixed source-comparison checkpoint endpoint')
    require(sha(path/'adapter_model.safetensors')==pin['adapter_model.safetensors'],'Wrong fixed adapter tensors')
    require(cfg['model_lock_sha256']==base['model_lock_sha256'] and cfg['base_files_sha256'] and
        all(base['files_sha256'].get(name)==expected for name,expected in cfg['base_files_sha256'].items()),
        'Adapter and released base/lock differ')
    ac=read(path/'adapter_config.json')
    require(ac['peft_type']=='LORA' and ac['r']==16 and ac['lora_alpha']==32 and ac.get('bias')=='none' and
        not ac.get('modules_to_save'),'Only fixed LoRA r16/alpha32 allowed')
    with safe_open(path/'adapter_model.safetensors',framework='pt',device='cpu') as f:
        names=list(f.keys());require(len(names)==372 and all('.lora_A.' in n or '.lora_B.' in n for n in names),
            'Need all372 LoRA-only tensors')
        for name in names:
            shape=f.get_slice(name).get_shape();require(len(shape)==2 and shape[0 if '.lora_A.' in name else 1]==16,
                'LoRA tensor rank differs')
        left={name.replace('.lora_A.','.lora_B.') for name in names if '.lora_A.' in name}
        right={name for name in names if '.lora_B.' in name}
        require(left==right and len(left)==186,'LoRA A/B tensor pairs are incomplete')
    files=('adapter_model.safetensors','adapter_config.json','run_config.json','progress.json','COMPLETE')
    return {'path':str(path),'files_sha256':{n:sha(path/n) for n in files},'progress':progress,'n_lora_tensors':372,
        'schema':'strict base_files_sha256 and model_lock; supports legacySFT and jointRL schema without rewriting CP'}


def native_batch(items,pad_id,device='cpu'):
    from decider.model import collate
    require(all(item['golds']==[0] for item in items),'Structural dummy gold must be constant0')
    batch=collate(items,pad_id)
    # Golds are intentionally discarded before the forward, not merely ignored
    # by convention. No GT or dummy gold enters model.slot_logits arguments.
    return {key:batch[key].to(device) for key in FORWARD_KEYS}


def logits_to_record(meta,logits,config_sha,model_identity):
    k=meta['n_options'];z=logits[:k].float()
    require(z.ndim==1 and len(z)==k and bool(torch.isfinite(z).all()),'Nonfinite/incomplete native option logits')
    logp=z.log_softmax(-1);p=logp.exp()
    require(bool(torch.isfinite(logp).all()) and bool(torch.isfinite(p).all()),'Nonfinite native option probabilities')
    result={key:meta[key] for key in ('row_uid','id','domain','dataset','task','user_id')}
    result.update(schema=RECORD_SCHEMA,status='success',model=model_identity,
        input_row_sha256=meta['input_row_sha256'],config_sha256=config_sha,
        probabilities=p.cpu().tolist(),log_probabilities=logp.cpu().tolist(),logits=z.cpu().tolist(),
        prediction_index=int(z.argmax()),context_audit={'history_policy':'compiler exact original native IDs; no truncation',
            'native_input_ids_sha256':meta['native_input_ids_sha256'],'n_tokens':meta['n_tokens'],
            'metadata_sanitized':meta.get('metadata_sanitized',{})},
        exposure_audit={'test_labels_read':False,'golds':'constant0 structural field, excluded from forward',
            'selection':'fixed released base/SFT4375/jointRL4 endpoint; no test selection','temperature':1.0},
        source_row_index=meta['source_row_index'])
    result['record_sha256']=digest(result);return result


def validate_record(record,meta,config_sha,model):
    require(record.get('record_sha256')==digest({k:v for k,v in record.items() if k!='record_sha256'}),'Journal record checksum differs')
    z=record.get('logits',[])
    require(len(z)==meta['n_options'] and all(type(v) in (int,float) and math.isfinite(v) for v in z),'Invalid recovered native logits')
    expected=logits_to_record(meta,torch.tensor(z,dtype=torch.float32),config_sha,model)
    float_keys={'probabilities','log_probabilities','record_sha256'}
    require({k:v for k,v in record.items() if k not in float_keys}==
        {k:v for k,v in expected.items() if k not in float_keys},'Recovered native UID/model mapping differs')
    p,lp=record.get('probabilities',[]),record.get('log_probabilities',[])
    require(len(p)==len(lp)==meta['n_options'] and all(type(x) in (int,float) and math.isfinite(x) for x in p+lp),
        'Invalid recovered probability cardinality or finite values')
    require(all(0<=x<=1 for x in p) and abs(math.fsum(p)-1)<1e-5,'Recovered probabilities are not normalized')
    # CUDA and CPU FP32 log_softmax can differ by an ulp; hashes remain exact,
    # while the independent mathematical check permits that rounding only.
    require(all(math.isclose(a,b,rel_tol=2e-6,abs_tol=2e-7) for a,b in zip(p,expected['probabilities'])) and
        all(math.isclose(a,b,rel_tol=2e-6,abs_tol=2e-6) for a,b in zip(lp,expected['log_probabilities'])),
        'Recovered native T1 probabilities/log-probabilities differ')


def recover_journal(path,metas,config_sha,model,resume,*,sealed=False):
    path=Path(path)
    if not path.exists():return []
    require(resume,'Existing native journal requires explicit --resume')
    result=[];last=0
    with path.open('rb' if sealed else 'rb+') as f:
        while True:
            line=f.readline()
            if not line:break
            if not line.endswith(b'\n'):
                require(not sealed,'A sealed native journal has a truncated tail')
                f.truncate(last);break
            require(len(result)<len(metas),'Journal contains extra or duplicate rows')
            try:record=json.loads(line)
            except ValueError as exc:raise ValueError('Corrupt complete native journal record') from exc
            validate_record(record,metas[len(result)],config_sha,model);result.append(record);last=f.tell()
    return result


def microbatches(indices,lengths,max_rows,max_tokens):
    group=[];longest=0
    for index in indices:
        length=int(lengths[index]);require((length+63)//64*64<=max_tokens,'Single full native input exceeds fixed padded token budget')
        if group and (len(group)>=max_rows or (max(longest,length)+63)//64*64*(len(group)+1)>max_tokens):
            yield group;group=[];longest=0
        group.append(index);longest=max(longest,length)
    if group:yield group


def infer(args):
    guard=install_gt_guard(args.forbidden_path);shard=CompiledShard(args.compiled,args.shard_index)
    eligible=shard.root_ready['production_result_eligible']
    require(type(eligible) is bool and (args.allow_smoke or eligible),'Smoke native cache is not production')
    model_path,adapter_path,reference=resolve_policy(args.policy,args.reference_root)
    base,_=common.model_identity(model_path,None,args.model_lock)
    require(shard.root_ready['tokenizer_sha256']==base['files_sha256']['tokenizer.json'],
        'Compiled native tokenizer differs from fixed released model')
    adapter=adapter_identity(adapter_path,args.policy,base)
    public={'policy':args.policy,'base_model_sha256':base['files_sha256']['model.safetensors'],
        'adapter_sha256':adapter['files_sha256']['adapter_model.safetensors'] if adapter else None}
    out=Path(args.out).resolve();out.mkdir(parents=True,exist_ok=True)
    lock=(out/'run.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    config={'schema':SCHEMA,'policy':args.policy,'base':base,'adapter':adapter,'reference':reference,
        'input':shard.identity,'compiled_root_ready':shard.root_ready,'source_sha256':source_identity(),
        'model':public,'batch_rows':args.batch_rows,'batch_tokens':args.batch_tokens,'device':args.device,
        'temperature':1.0,'calibration':'none','guard_forbidden_paths':guard,'out':str(out),
        'peft_legacy_base_config_aliases':dict(_LEGACY_ALIAS_PROOFS),
        'guard_approved_exact_files_sha256':approved_model_files(),
        'production_result_eligible':eligible,
        'forward_fields':list(FORWARD_KEYS),'constant_structural_gold':0,'test_labels_read':False,
        'versions':{name:importlib.metadata.version(name) for name in ('torch','transformers','peft','numpy')}}
    if (out/'run_config.json').exists():
        require(args.resume and read(out/'run_config.json')==config,'Native run/config is immutable')
    else:atomic(out/'run_config.json',config)
    config_sha=digest(config);journal=out/'predictions.jsonl'
    if (out/'COMPLETE').exists():
        seal=read(out/'COMPLETE');require(seal['status']=='PASS','Completed native shard status differs')
        require(set(seal['files_sha256'])=={'run_config.json','predictions.jsonl','loading_info.json','progress.json'} and
            all((out/name).resolve().is_relative_to(out) and sha(out/name)==expected for name,expected in seal['files_sha256'].items()),
            'Changed completed native shard')
        recovered=recover_journal(journal,shard.metas,config_sha,public,args.resume,sealed=True)
        require(len(recovered)==shard.n,'Completed native shard coverage differs')
        print(json.dumps({'status':'already_complete','n_rows':shard.n}),flush=True);return
    recovered=recover_journal(journal,shard.metas,config_sha,public,args.resume)
    model,loading=common.load_model(model_path,adapter_path);model.to(args.device);model.eval()
    atomic(out/'loading_info.json',loading);completed=len(recovered);t=time.monotonic()
    def score(indices):
        items=[shard.item(i) for i in indices];batch=native_batch(items,model.tok.pad_token_id,args.device)
        with torch.inference_mode():z=model.slot_logits(**batch).float()
        require(len(z)==len(indices),'Native forward dropped rows')
        return [logits_to_record(shard.metas[i],logit,config_sha,public) for i,logit in zip(indices,z)]
    with journal.open('a') as handle:
        for indices in microbatches(range(completed,shard.n),shard.arrays['lengths'],args.batch_rows,args.batch_tokens):
            results=common.split_on_oom(indices,score,lambda count:print(json.dumps({'event':'oom_split','n':count}),flush=True))
            for result in results:
                validate_record(result,shard.metas[completed],config_sha,public)
                handle.write(json.dumps(result,ensure_ascii=False,allow_nan=False)+'\n');handle.flush();os.fsync(handle.fileno());completed+=1
            atomic(out/'progress.json',{'status':'RUNNING','n_completed':completed,'n_assigned':shard.n,
                'elapsed_seconds':time.monotonic()-t,'new_rows':completed-len(recovered),'time':datetime.now().astimezone().isoformat()})
            if completed<=3 or completed%100<args.batch_rows:
                print(json.dumps({'n_completed':completed,'n_assigned':shard.n,'elapsed_seconds':time.monotonic()-t}),flush=True)
    require(completed==shard.n,'Incomplete native shard')
    require(source_identity()==config['source_sha256'],'Native implementation changed during inference')
    require(sha(shard.root/'READY.json')==shard.identity['root_ready_sha256'] and
        sha(shard.root/'COMPLETE.json')==shard.identity['root_complete_sha256'] and
        sha(shard.path/'READY.json')==shard.identity['shard_ready_sha256'] and
        all(sha(shard.path/name)==entry['sha256'] for name,entry in shard.file_identity.items()),
        'Compiled native input changed during inference')
    atomic(out/'progress.json',{'status':'COMPLETE','n_completed':completed,'n_assigned':shard.n,
        'elapsed_seconds':time.monotonic()-t,'new_rows':completed-len(recovered)})
    atomic(out/'COMPLETE',{'schema':SCHEMA,'status':'PASS','n_rows':completed,'n_failures':0,
        'assigned_uids_sha256':shard.identity['assigned_uids_sha256'],'config_sha256':config_sha,
        'test_labels_read':False,'production_result_eligible':config['production_result_eligible'],
        'files_sha256':{name:sha(out/name) for name in ('run_config.json','predictions.jsonl','loading_info.json','progress.json')}})


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--compiled',required=True);p.add_argument('--shard-index',required=True,type=int)
    p.add_argument('--policy',choices=POLICIES,required=True);p.add_argument('--out',required=True)
    p.add_argument('--reference-root',default=str(BASE/'runs/reference_models'))
    p.add_argument('--model-lock',default=str(ROOT/'configs/decider_model_lock.json'))
    p.add_argument('--batch-rows',type=int,default=2);p.add_argument('--batch-tokens',type=int,default=16384)
    p.add_argument('--device',default='cuda:0');p.add_argument('--resume',action='store_true')
    p.add_argument('--allow-smoke',action='store_true');p.add_argument('--forbidden-path',action='append',default=[])
    args=p.parse_args(argv);require(args.shard_index>=0 and args.batch_rows>=1 and args.batch_tokens>=64,'Invalid native inference dimensions')
    infer(args)


if __name__=='__main__':main()
