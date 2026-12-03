#!/usr/bin/env python3
"""Derive all fixed OOD inputs with empty history, then compile native IDs.

No old input IDs, old native cache, label sidecar or model weight is consumed.
The frozen compiler only sees the newly derived GT-free inputs and new hashes.
"""
from __future__ import annotations
import argparse
from collections import Counter
from functools import lru_cache
import hashlib
import json
import subprocess
import sys
from pathlib import Path
import empty_history_common as c
import compile_native_source_test as native
from recovery_consumer_runtime import isolated


def prefix_boundary(row):
 from prepare_benchmark import HISTORY_MARKERS
 prefix=row['context_prefix'];c.require(isinstance(prefix,str),'Invalid prefix')
 markers=[m for m in HISTORY_MARKERS if prefix.endswith(m)]
 c.require(len(markers)==1 and prefix.count(markers[0])==1,'Prefix has no unique terminal history boundary')
 # All actual interactions were split after this marker by the frozen exporter.
 if row['task']=='rating':
  lines=prefix.split('\n');c.require(len(lines)==2 and lines[0].startswith('Target item: '),'Rating prefix includes more than target metadata/history header')
  c.require(json.loads(lines[0][len('Target item: '):])==row['target_item'],'Rating target metadata differs')
 return prefix


def empty_row(row,encode):
 c.require(set(row)==c.FIELDS,'Unexpected inference input fields, including possible old prompt')
 c.reject_gt(row);native.visible_state(row);prefix=prefix_boundary(row)
 c.require(row['id']==row['row_uid'] and row['domain'] in c.COUNTS,'Wrong frozen UID/domain')
 new={k:row[k] for k in row if k not in ('history_lines','metadata_sanitized')};new['history_lines']=[]
 meta={'native_index':row['metadata_sanitized']['native_index'],'visible_context_sha256':hashlib.sha256(prefix.encode()).hexdigest(),'visible_history_count':0}
 ids=list(encode('Context:\n'+prefix))+list(encode(native.suffix_text(row)))
 c.require(0<len(ids)<=c.MAX_LENGTH,'Empty-history target/question/options exceed8192; no dropping/truncation is allowed')
 meta['native_input_ids_sha256']=c.jhash(ids);new['metadata_sanitized']=meta
 for k in c.FIELDS-{'history_lines','metadata_sanitized'}:c.require(new[k]==row[k],'Ablation changed non-history input')
 c.require(native.encode_row(new,encode,encode)==ids,'New native encoding is not repeatable')
 return new,ids


def derive(inputs=c.INPUTS,tokenizer=c.TOKENIZER,out=c.DATA,*,fixture=False):
 inputs,tokenizer,out=map(lambda p:Path(p).resolve(),(inputs,tokenizer,out));ready=inputs.with_name('READY.json')
 c.require(out.is_relative_to(c.BASE) or fixture,'Production empty-history inputs must reside on data3')
 spec=c.read(ready);c.require(Path(spec['inputs']['path']).resolve()==inputs and c.sha(inputs)==spec['inputs']['sha256'],'Frozen original input seal changed')
 expected=int(spec['rows']);c.require(fixture or expected==c.N and spec['domains']==c.COUNTS,'Only full fixed31695 OOD rows are allowed')
 if not fixture:c.require(inputs==c.INPUTS.resolve() and tokenizer==c.TOKENIZER.resolve() and spec['inputs']['sha256']==c.INPUT_SHA and c.sha(tokenizer)==c.TOKENIZER_SHA,'Only original sealed inputs/tokenizer may be ablated')
 source_map=c.sources();tokenizer_sha=c.sha(tokenizer);original_ready=c.sha(ready)
 if (out/'COMPLETE.json').exists():return verify_data(out)
 c.require(not out.exists(),'Unsealed empty-history data output retained; do not overwrite')
 out.mkdir(parents=True)
 guard=native.install_readonly_guard(inputs,ready,tokenizer,out)
 from tokenizers import Tokenizer
 tok=Tokenizer.from_file(str(tokenizer))
 @lru_cache(maxsize=512)
 def encode(text):return tuple(tok.encode(text,add_special_tokens=False).ids)
 domains=Counter();tasks=Counter();seen=set();max_tokens=0
 with inputs.open() as f,(out/'inputs.jsonl').open('w') as dest,(out/'alignment.jsonl').open('w') as bridge:
  for i,line in enumerate(f):
   row=json.loads(line);uid=row['row_uid'];c.require(uid not in seen,'Duplicate original UID');seen.add(uid)
   new,ids=empty_row(row,encode);domains[new['domain']]+=1;tasks[new['domain']+'__'+new['task']]+=1;max_tokens=max(max_tokens,len(ids))
   dest.write(json.dumps(new,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')
   bridge.write(json.dumps(dict(row_uid=uid,source_row_index=i,full_input_row_sha256=c.jhash(row),empty_input_row_sha256=c.jhash(new),
       full_native_input_ids_sha256=row['metadata_sanitized']['native_input_ids_sha256'],empty_native_input_ids_sha256=c.jhash(ids),
       invariant_semantics_sha256=c.jhash({k:row[k] for k in c.FIELDS-{'history_lines','metadata_sanitized'}})),ensure_ascii=False,separators=(',',':'))+'\n')
 c.require(len(seen)==expected and dict(domains)==spec['domains'],'Ablation lost/added/cohort-filtered rows')
 c.verify_sources(source_map)
 manifest=dict(schema=c.DATA_SCHEMA,status='PASS',rows=expected,domains=dict(domains),tasks=dict(tasks),production_result_eligible=not fixture,
    source_input=str(inputs),source_input_sha256=spec['inputs']['sha256'],source_ready_sha256=original_ready,source_sha256=source_map,
    tokenizer=str(tokenizer),tokenizer_sha256=tokenizer_sha,history_condition='empty_visible_history',max_length=c.MAX_LENGTH,max_compiled_tokens=max_tokens,
    inputs_sha256=c.sha(out/'inputs.jsonl'),alignment_sha256=c.sha(out/'alignment.jsonl'),
    non_history_fields_unchanged=True,old_native_hash_not_in_model_metadata=True,labels_read=False,isolation=guard)
 c.stable(out/'manifest.json',manifest)
 c.stable(out/'READY.json',dict(schema=c.DATA_SCHEMA,status='PASS',rows=expected,domains=dict(domains),
    inputs=dict(path=str(out/'inputs.jsonl'),sha256=manifest['inputs_sha256'],rows=expected,bytes=(out/'inputs.jsonl').stat().st_size),labels='absent; scorer only uses original sealed label sidecar',
    history_condition='empty_visible_history',source_manifest_sha256=c.sha(out/'manifest.json')))
 c.stable(out/'COMPLETE.json',dict(schema=c.DATA_SCHEMA+'_seal',status='PASS',files_sha256={n:c.sha(out/n) for n in ('manifest.json','READY.json','inputs.jsonl','alignment.jsonl')}))
 return manifest


def verify_data(out):
 out=Path(out);manifest=c.read(out/'manifest.json');seal=c.read(out/'COMPLETE.json')
 c.require(manifest['schema']==c.DATA_SCHEMA and seal['schema']==c.DATA_SCHEMA+'_seal' and set(seal['files_sha256'])=={'manifest.json','READY.json','inputs.jsonl','alignment.jsonl'} and manifest['status']==seal['status']=='PASS' and manifest['history_condition']=='empty_visible_history' and
    manifest['max_length']==8192 and manifest['labels_read'] is False and manifest['non_history_fields_unchanged'] is True,'Wrong empty-history data identity')
 for n,h in seal['files_sha256'].items():c.require(Path(n).name==n and c.sha(out/n)==h,'Changed empty-history derived data')
 if manifest['production_result_eligible']:c.require(manifest['source_input']==str(c.INPUTS.resolve()) and manifest['source_input_sha256']==c.INPUT_SHA and manifest['tokenizer_sha256']==c.TOKENIZER_SHA and manifest['rows']==c.N and manifest['domains']==c.COUNTS,'Production ablation source identity changed')
 c.verify_sources(manifest['source_sha256']);return manifest


def compile_shard(job):
 # Top-level named function is spawn-pickleable; no original globals are edited.
 def encode_row(row,*args):
  c.require(row['history_lines']==[] and set(row['metadata_sanitized'])=={'native_index','visible_context_sha256','visible_history_count','native_input_ids_sha256'} and
     row['metadata_sanitized']['visible_history_count']==0,'History or old audit fields returned to derived model input')
  ids=native.encode_row(row,*args);c.require(len(ids)<=8192,'Native empty-history cap exceeded');return ids
 return isolated(native.compile_shard,{'__file__':__file__,'SCHEMA':c.CACHE_SCHEMA,'encode_row':encode_row})(job)


def compile_cache(data=c.DATA,tokenizer=c.TOKENIZER,out=c.COMPILED,*,workers=4):
 data,tokenizer,out=map(lambda p:Path(p).resolve(),(data,tokenizer,out));manifest=verify_data(data)
 c.require(c.sha(tokenizer)==manifest['tokenizer_sha256'],'Ablation compiler/tokenizer differs')
 source_map=c.sources();config_sha=c.sha(data/'manifest.json');data_ready_sha=c.sha(data/'READY.json')
 implementation=isolated(native.build,{'__file__':__file__,'SCHEMA':c.CACHE_SCHEMA,'compile_shard':compile_shard})
 # The frozen compiler already defines a three-row nonproduction fixture.
 # Preserve that flag rather than marking a tiny fixture production eligible.
 compatibility=None if manifest['production_result_eligible'] else 3
 c.require(compatibility is None or manifest['rows']==3 and data.name=='validation','CPU fixture must be exactly validation3')
 result=implementation(data/'inputs.jsonl',tokenizer,out,workers=workers,compatibility_rows=compatibility)
 c.require(result['n_questions']==manifest['rows'] and result['source_input_sha256']==manifest['inputs_sha256'],'Ablation native UID scope differs')
 c.stable(out/'ABLATION_COMPLETE.json',dict(schema=c.CACHE_SCHEMA+'_condition_seal',status='PASS',history_condition='empty_visible_history',
   data_directory=str(data),data_manifest_sha256=config_sha,data_ready_sha256=data_ready_sha,source_sha256=source_map,max_length=8192,
   n_questions=manifest['rows'],original_rows_preserved=True,production_result_eligible=manifest['production_result_eligible'],labels_read=False,
   all_native_id_hashes_scope='new empty-history inputs only; intentionally not full-history IDs',
   files_sha256={'READY.json':c.sha(out/'READY.json'),'COMPLETE.json':c.sha(out/'COMPLETE.json')}))
 return result


def verify_cache(out,*,production=True):
 out=Path(out);seal=c.read(out/'ABLATION_COMPLETE.json');root=c.read(out/'READY.json')
 c.require(seal['schema']==c.CACHE_SCHEMA+'_condition_seal' and seal['status']=='PASS' and seal['history_condition']=='empty_visible_history' and
   seal['labels_read'] is False and seal['max_length']==8192 and seal['original_rows_preserved'] is True and
   root['schema']==c.CACHE_SCHEMA and root['labels_read'] is False and seal['n_questions']==root['n_questions'],'Wrong native empty-history condition/cache')
 c.require(root['production_result_eligible']==seal['production_result_eligible'],'Compiler/condition eligibility differs')
 if production:c.require(seal['production_result_eligible'] is True and root['n_questions']==c.N and root['domains']==c.COUNTS,'Only full31695 production ablation allowed')
 for n,h in seal['files_sha256'].items():c.require(Path(n).name==n and c.sha(out/n)==h,'Changed ablation native seal')
 data=Path(seal['data_directory']);c.require(c.sha(data/'manifest.json')==seal['data_manifest_sha256'] and c.sha(data/'READY.json')==seal['data_ready_sha256'],'Ablation data/cache bridge changed')
 manifest=c.read(data/'manifest.json')
 c.require(root['source_input_sha256']==manifest['inputs_sha256'] and root['tokenizer_sha256']==manifest['tokenizer_sha256'] and
   root['n_questions']==manifest['rows'] and root['production_result_eligible']==manifest['production_result_eligible'],'Native cache belongs to a different intervention/tokenizer')
 complete=c.read(out/'COMPLETE.json')
 c.require(complete['schema']==c.CACHE_SCHEMA+'_seal' and complete['status']=='PASS' and
   complete['ready_sha256']==c.sha(out/'READY.json'),'Changed native root seal')
 for n,h in complete['files_sha256'].items():
  p=(out/n).resolve();c.require(p.is_relative_to(out.resolve()) and c.sha(p)==h,'Changed native root payload')
 start=0
 for i,spec in enumerate(root['shards']):
  c.require(spec['directory']==f'shard{i}' and spec['global_start']==start and spec['global_end_exclusive']-start==spec['n_questions'],'Changed native partition')
  start=spec['global_end_exclusive'];directory=out/spec['directory']
  c.require(c.sha(out/spec['ready_file'])==spec['ready_sha256'] and c.sha(out/spec['complete_file'])==spec['complete_sha256'],'Changed native child marker')
  child=c.read(directory/'COMPLETE.json')
  c.require(child['schema']==c.CACHE_SCHEMA+'_shard_seal' and child['status']=='PASS','Wrong native child seal')
  c.require(child['ready_sha256']==c.sha(directory/'READY.json'),'Native child READY differs')
  for n,h in child['files_sha256'].items():
   p=(directory/n).resolve();c.require(p.is_relative_to(directory.resolve()) and c.sha(p)==h,'Changed compiled empty-history payload')
 c.require(start==root['n_questions'],'Native partitions omit a registered row')
 c.verify_sources(seal['source_sha256']);return seal,root


def main(argv=None):
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=('derive','compile','build'));p.add_argument('--inputs',type=Path,default=c.INPUTS);p.add_argument('--data',type=Path,default=c.DATA);p.add_argument('--out',type=Path,default=c.COMPILED);p.add_argument('--tokenizer',type=Path,default=c.TOKENIZER);p.add_argument('--workers',type=int,default=4)
 a=p.parse_args(argv)
 # Derivation and compilation have intentionally incompatible irreversible
 # read/write guards. Keep them in separate processes, never weaken either.
 if a.mode=='build':
  subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),'derive','--inputs',str(a.inputs),'--tokenizer',str(a.tokenizer),'--data',str(a.data)],check=True)
 elif a.mode=='derive':derive(a.inputs,a.tokenizer,a.data)
 if a.mode in ('compile','build'):compile_cache(a.data,a.tokenizer,a.out,workers=a.workers)
 print(json.dumps({'status':'PASS','mode':a.mode}))


if __name__=='__main__':main()
