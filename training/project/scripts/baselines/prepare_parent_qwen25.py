#!/usr/bin/env python3
"""Prepare a pinned Qwen2.5-3B parent contrast; download/tokenize only, never CUDA.

The parent and UserMirrorer use identical official tokenizer bytes and the
frozen UserMirrorer prompting code. Both direct and reasoning512 are declared
before test scoring. This is a weight contrast, not a capacity/data-matched
comparison to Decider. Public checkpoint exposure remains incompletely known.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil

from huggingface_hub import HfApi, snapshot_download
from metrics import atomic_json, digest, require

ROOT = Path(__file__).resolve().parents[2]
BASE = Path('/data3/lyq/usersim_baselines_20261022')
REPO = 'Qwen/Qwen2.5-3B-Instruct'
REVISION = 'aa8e72537993ba99e69dfaafa59ed015b17504d1'
DIRECTORY = 'Qwen2.5-3B-Instruct'
ADAPTER_SHA = 'a0aed31626c3d98f555b43c855d435fff907cad86e06ff077c957fcdf91a22ad'
TOKENIZER_NAMES = ('LICENSE', 'merges.txt', 'tokenizer.json', 'tokenizer_config.json', 'vocab.json')
ARCHITECTURE_KEYS = ('model_type','architectures','hidden_size','intermediate_size','num_hidden_layers',
                     'num_attention_heads','num_key_value_heads','vocab_size','max_position_embeddings',
                     'rope_theta','tie_word_embeddings')


def read(path): return json.loads(Path(path).read_text())
def stamp(): return datetime.now(timezone.utc).isoformat()
def jhash(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()


def official_file(remote):
    lfs = getattr(remote, 'lfs', None)
    return {'name': remote.rfilename, 'bytes': remote.size,
            'git_blob_sha1': getattr(remote,'blob_id',None),
            'lfs_sha256': lfs.get('sha256') if isinstance(lfs,dict) else getattr(lfs,'sha256',None)}


def verify_official_file(path, remote):
    path=Path(path); require(path.is_file(), 'Missing official file: '+str(path))
    require(path.stat().st_size==remote['bytes'], 'Official size mismatch: '+str(path))
    actual=digest(path)
    if remote.get('lfs_sha256'):
        require(actual==remote['lfs_sha256'], 'Official LFS SHA256 mismatch: '+str(path))
    else:
        require(isinstance(remote.get('git_blob_sha1'),str), 'Missing official Git blob identity')
        h=hashlib.sha1();h.update(b'blob '+str(path.stat().st_size).encode()+b'\0')
        with path.open('rb') as f:
            for b in iter(lambda:f.read(4<<20),b''):h.update(b)
        require(h.hexdigest()==remote['git_blob_sha1'], 'Official Git blob mismatch: '+str(path))
    return {'sha256':actual,'bytes':path.stat().st_size,
            'official_lfs_sha256':remote.get('lfs_sha256'),'official_git_blob_sha1':remote.get('git_blob_sha1')}


def verify_model(directory):
    directory=Path(directory);manifest=read(directory/'baseline_model_manifest.json')
    require(manifest['status']=='PASS' and manifest['repo_id']==REPO and manifest['revision']==REVISION,
            'Wrong pinned parent checkpoint')
    require(Path(manifest['local_dir']).resolve()==directory.resolve(), 'Parent directory identity differs')
    for name,want in manifest['files_sha256'].items():
        p=(directory/name).resolve();require(p.is_relative_to(directory.resolve()) and digest(p)==want,
                                            'Parent payload changed: '+name)
    require(manifest['source_sha256']==digest(__file__), 'Parent preparation source changed')
    return manifest


def download(base=BASE):
    base=Path(base).resolve();directory=base/'models'/DIRECTORY;directory.mkdir(parents=True,exist_ok=True)
    if (directory/'baseline_model_manifest.json').exists(): return verify_model(directory)
    request={'schema':'qwen25_parent_checkpoint_request_v1','repo_id':REPO,'revision':REVISION,
             'local_dir':str(directory),'source_sha256':digest(__file__),'cuda_allowed':False}
    rp=directory/'baseline_model_request.json'
    if rp.exists():require(read(rp)==request,'Parent request/source changed')
    else:atomic_json(rp,request)
    info=HfApi().model_info(REPO,revision=REVISION,files_metadata=True)
    require(info.sha==REVISION,'Official revision resolution changed')
    wanted=[x for x in info.siblings if x.rfilename.endswith(('.json','.safetensors','.jinja')) or
            x.rfilename in ('README.md','LICENSE','merges.txt','vocab.txt')]
    records=[official_file(x) for x in wanted]
    require(all(type(x['bytes']) is int and x['bytes']>=0 for x in records),'Missing official file metadata')
    require(any(x['name'].endswith('.safetensors') for x in records),'No actual parent weights')
    official={'repo_id':REPO,'revision':REVISION,'files':records}
    op=directory/'OFFICIAL_FILES.json'
    if op.exists():require(read(op)==official,'Official file list changed at fixed revision')
    else:atomic_json(op,official)
    require(shutil.disk_usage(base).free>sum(x['bytes'] for x in records)+(10<<30),'Insufficient data3 disk space')
    snapshot_download(REPO,revision=REVISION,local_dir=directory,
        cache_dir=base/'cache/huggingface/hub',allow_patterns=[x['name'] for x in records],max_workers=2)
    entries={x['name']:verify_official_file(directory/x['name'],x) for x in records}
    tok=directory/'tokenizer';tok.mkdir(exist_ok=True)
    umtok=base/'models/UserMirrorer-Qwen-DPO/tokenizer'
    for name in TOKENIZER_NAMES:
        require(name in entries and digest(umtok/name)==entries[name]['sha256'],
                'Parent tokenizer differs from pinned UserMirrorer tokenizer: '+name)
        dest=tok/name
        if not dest.exists():shutil.copyfile(directory/name,dest)
        require(digest(dest)==entries[name]['sha256'],'Tokenizer copy changed: '+name)
        entries['tokenizer/'+name]={**entries[name],'copied_from_official_root':name}
    cfg=read(directory/'config.json');umcfg=read(base/'models/UserMirrorer-Qwen-DPO/config.json')
    differences={k:[cfg.get(k),umcfg.get(k)] for k in ARCHITECTURE_KEYS if cfg.get(k)!=umcfg.get(k)}
    require(not differences,'Parent/UserMirrorer architecture differs: '+json.dumps(differences))
    manifest={**request,'status':'PASS','prepared_at':stamp(),'files':entries,
        'files_sha256':{name:x['sha256'] for name,x in entries.items()},
        'official_metadata_sha256':digest(op),'architecture_fields':{k:cfg.get(k) for k in ARCHITECTURE_KEYS},
        'tokenizer_revision':REVISION,'tokenizer_equivalent_to':str(umtok),
        'comparison_role':'Only model weights differ from UserMirrorer under matching prompt/tokenizer/recipe; not data/capacity-matched to Decider.',
        'exposure_audit':{'label':'public-general-parent-pretraining-exposure-unknown',
            'strict_unseen_domain_evidence':False,'source':'Official Qwen2.5 model card; raw pretraining/finetuning corpus overlap is not fully auditable.'},
        'trust_remote_code':False,'cuda_loaded':False}
    atomic_json(directory/'baseline_model_manifest.json',manifest)
    print(json.dumps({'status':'PASS','directory':str(directory),'revision':REVISION,
                      'bytes':sum(x['bytes'] for x in entries.values()),'cuda_loaded':False}),flush=True)
    return manifest


def cpu_equivalence(base=BASE):
    import usermirrorer_adapter as adapter
    from transformers import AutoTokenizer
    base=Path(base).resolve();directory=base/'models'/DIRECTORY
    require(digest(ROOT/'scripts/baselines/usermirrorer_adapter.py')==ADAPTER_SHA,'Frozen scoring adapter changed')
    manifest=verify_model(directory);umtok=base/'models/UserMirrorer-Qwen-DPO/tokenizer'
    tokenizers=[AutoTokenizer.from_pretrained(p,local_files_only=True,trust_remote_code=False)
                for p in (umtok,directory/'tokenizer')]
    systems=adapter.official_systems(ROOT/'third_party/baselines/usermirrorer')
    examples={}
    inputs=base/'runs/data/test/inputs.jsonl';ready=read(inputs.parent/'READY.json')
    require(digest(inputs)==ready['inputs']['sha256'] and ready['rows']==31695,'Changed fixed31695 inputs')
    # Inspect inputs only, retaining the first row of each declared task. Exact
    # tokenizer byte equality generalizes beyond these representative probes.
    for line in inputs.open():
        row=json.loads(line);examples.setdefault((row['domain'],row['task']),row)
    records=[]
    for (_, _),row in examples.items():
        for mode in ('direct','reasoning'):
            packed=[adapter.pack_prompt(row,t,16384,'usermirrorer',mode,systems,'frozen_keep_all') for t in tokenizers]
            require(packed[0]==packed[1],'Parent/UM packed prompt or option IDs differ: '+row['row_uid'])
            records.append({'row_uid':row['row_uid'],'mode':mode,**packed[0]['context_audit'],
                            'option_token_ids':packed[0]['option_token_ids']})
    out=base/'runs/parent_supplement';out.mkdir(parents=True,exist_ok=True)
    proof={'schema':'qwen25_parent_prompt_equivalence_v1','status':'PASS','no_labels_read':True,
           'cuda_loaded':False,'input_sha256':ready['inputs']['sha256'],'rows_in_original_test':31695,
           'tokenizer_files_sha256':{n:digest(umtok/n) for n in TOKENIZER_NAMES},
           'parent_model_manifest_sha256':digest(directory/'baseline_model_manifest.json'),
           'records':records,'n_probes':len(records),'frozen_adapter_sha256':ADAPTER_SHA,
           'source_sha256':digest(__file__),'history_dropped':0,'equivalence_basis':'Exact official tokenizer file bytes + exact same frozen prompt code; representative per-task direct/reasoning packed-ID equality.'}
    pp=out/'prompt_equivalence.json'
    if pp.exists():require(read(pp)==proof,'Changed sealed parent prompt equivalence')
    else:atomic_json(pp,proof)
    return proof


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--base',type=Path,default=BASE)
    p.add_argument('--mode',choices=('download','cpu-equivalence','all'),default='all');args=p.parse_args(argv)
    os.environ['CUDA_VISIBLE_DEVICES']=''
    for k,s in [('HF_HOME','cache/huggingface'),('HF_HUB_CACHE','cache/huggingface/hub'),('TMPDIR','cache/tmp')]:
        d=args.base/s;d.mkdir(parents=True,exist_ok=True);os.environ[k]=str(d)
    if args.mode in ('download','all'):download(args.base)
    if args.mode in ('cpu-equivalence','all'):
        proof=cpu_equivalence(args.base);print(json.dumps({'status':'PASS','n_probes':proof['n_probes'],'cuda_loaded':False}),flush=True)
    return 0

if __name__=='__main__':raise SystemExit(main())
