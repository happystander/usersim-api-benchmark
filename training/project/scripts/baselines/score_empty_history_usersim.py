#!/usr/bin/env python3
"""Score both registered empty-history policies after all producer seals pass.

Different full/empty input hashes are explicit: an invariant semantic bridge
permits pairing by UID without falsely claiming byte-identical model inputs.
Only this standalone scorer opens the unchanged original GT sidecar.
"""
from __future__ import annotations
import argparse
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
import numpy as np
import empty_history_common as c
import metrics
import compare_baselines as comparison
import proper_score_comparison as proper
from compile_empty_history_usersim import verify_data,verify_cache
from empty_history_decider_adapter import engine

SCHEMA='usersim_empty_history_same_policy_comparison_v1'


def lines(path):return metrics.read_jsonl(path)
def records(path):return metrics.indexed(path)


def sealed_files(directory,marker,expected_schema=None):
 directory=Path(directory).resolve();seal=c.read(directory/marker)
 c.require(seal.get('status')=='PASS' and (expected_schema is None or seal.get('schema')==expected_schema),'Wrong/failed prediction seal')
 c.require(isinstance(seal.get('files_sha256'),dict) and seal['files_sha256'],'Prediction seal has no payload pins')
 for name,h in seal['files_sha256'].items():
  p=(directory/name).resolve();c.require(p.is_relative_to(directory) and c.sha(p)==h,'Changed sealed prediction payload: '+str(p))
 return seal


def intervention_bridge(full,empty,alignment,*,production=True):
 c.require(set(full)==set(empty)==set(alignment),'Full/empty/bridge UID coverage differs')
 if production:c.require(len(full)==c.N and dict(Counter(r['domain'] for r in full.values()))==c.COUNTS,'Fixed full31695 cohort differs')
 invariant=c.FIELDS-{'history_lines','metadata_sanitized'}
 indices=[]
 for uid,a in full.items():
  b,z=empty[uid],alignment[uid]
  c.reject_gt(a);c.reject_gt(b)
  c.require(a['row_uid']==b['row_uid']==uid and b['history_lines']==[],'History intervention is not empty or UID changed')
  c.require({k:a[k] for k in invariant}=={k:b[k] for k in invariant},'Intervention changed target/question/options/metadata semantics')
  c.require(c.jhash({k:a[k] for k in invariant})==z['invariant_semantics_sha256'],'Intervention invariant bridge changed')
  c.require(c.jhash(a)==z['full_input_row_sha256'] and c.jhash(b)==z['empty_input_row_sha256'],'Bridge model-input identities changed')
  c.require(a['metadata_sanitized']['native_input_ids_sha256']==z['full_native_input_ids_sha256'] and
   b['metadata_sanitized']['native_input_ids_sha256']==z['empty_native_input_ids_sha256'],'Bridge native IDs changed')
  c.require(b['metadata_sanitized']['visible_history_count']==0 and set(b['metadata_sanitized'])=={'native_index','visible_context_sha256','visible_history_count','native_input_ids_sha256'},'Old history audit fields leaked')
  indices.append(z['source_row_index'])
 c.require(indices==list(range(len(full))),'Bridge original source order changed')
 return dict(n_rows=len(full),uid_sha256=c.jhash(list(full)),invariant_fields=sorted(invariant),
   input_scopes_different=True,history_intervention_only=True,user_clustering='within-domain whole users; never pool reindexed IDs across domains')


def verify_empty_policy(policy,compiled,root,empty,*,production=True):
 c.fixed_model(policy);condition,ready=verify_cache(compiled,production=production);runtime=engine()
 count=4 if production else len(ready['shards']);all_predictions={};paths=[];evidence={}
 c.require(len(ready['shards'])==count,'Wrong fixed four-shard partition')
 for index,spec in enumerate(ready['shards']):
  directory=Path(root)/policy/f'shard{index}';seal=sealed_files(directory,'COMPLETE',c.RUN_SCHEMA)
  c.require(set(seal['files_sha256'])=={'run_config.json','predictions.jsonl','loading_info.json','progress.json'},'Unknown producer payload set')
  cfg=c.read(directory/'run_config.json');meta_path=Path(compiled)/spec['directory']/'uids.jsonl';metas=list(lines(meta_path));config_sha=runtime.digest(cfg)
  c.require(cfg['schema']==c.RUN_SCHEMA and cfg['policy']==policy and cfg['model']==c.fixed_model(policy),'Ablation model changed')
  c.require(cfg['temperature']==1.0 and cfg['calibration']=='none' and cfg['test_labels_read'] is False and cfg['constant_structural_gold']==0 and
   cfg['forward_fields']==list(runtime.FORWARD_KEYS) and cfg['batch_rows']==2 and cfg['batch_tokens']==16384,'Native prediction recipe changed')
  c.require(cfg['input']['compiled_root']==str(Path(compiled).resolve()) and cfg['input']['shard_index']==index and
   cfg['input']['root_ready_sha256']==c.sha(Path(compiled)/'READY.json') and
   cfg['input']['ablation_condition_seal_sha256']==c.sha(Path(compiled)/'ABLATION_COMPLETE.json') and
   cfg['compiled_root_ready']==ready and cfg['input']['history_condition']=='empty_visible_history','Producer references wrong model input condition')
  c.require(cfg['source_sha256']==c.sources(),'Unpinned inference source closure')
  c.require(seal['config_sha256']==config_sha and seal['n_rows']==len(metas)==spec['n_questions'] and seal['n_failures']==0 and
   seal['test_labels_read'] is False and seal['production_result_eligible']==production,'Incomplete/failed/fixture ablation predictions')
  rr=list(lines(directory/'predictions.jsonl'));c.require(len(rr)==len(metas),'Prediction count mismatch')
  for record,meta in zip(rr,metas):
   uid=record['row_uid'];c.require(uid in empty and uid not in all_predictions and meta['row_uid']==uid,'Repeated/extra/out-of-order ablation prediction')
   c.require(meta['input_row_sha256']==c.jhash(empty[uid]) and meta['native_input_ids_sha256']==empty[uid]['metadata_sanitized']['native_input_ids_sha256'],'Native UID/input map changed')
   runtime.validate_record(record,meta,config_sha,c.fixed_model(policy));all_predictions[uid]=record
  c.require(seal['assigned_uids_sha256']==runtime.digest([m['row_uid'] for m in metas]),'Sealed assigned UID order differs')
  paths.append(directory/'predictions.jsonl');evidence[str(directory/'COMPLETE')]=c.sha(directory/'COMPLETE')
 c.require(set(all_predictions)==set(empty),'Ablation lost rows; failures cannot become priors/NA')
 return paths,all_predictions,evidence


def verify_full_policy(policy,full,alignment,reference_root=None,*,production=True):
 directory=Path(reference_root or c.BASE/'runs/reference_models')/policy
 cfg=c.read(directory/'run_config.json');seal=c.read(directory/'COMPLETE');prediction_seal=c.read(directory/'PREDICTIONS_COMPLETE')
 for key,name in (('run_config_sha256','run_config.json'),('prediction_seal_sha256','PREDICTIONS_COMPLETE'),('metrics_sha256','metrics.json')):
  c.require(c.sha(directory/name)==seal[key],'Changed full-history reference seal')
 c.require(prediction_seal['run_config_sha256']==seal['run_config_sha256'] and prediction_seal['predictions_sha256']==c.sha(directory/'predictions.jsonl'),'Full-history prediction seal changed')
 c.require(cfg['schema']=='usersim_reference_import_v1' and cfg['model']==policy and cfg['rows']==len(full) and cfg['inputs_sha256']==c.sha(c.INPUTS),'Full-history reference scope changed')
 if production:
  c.require(cfg['domains']==c.COUNTS and all(c.sha(directory/name)==h for name,h in c.FULL_REF_PINS[policy].items()),'Not the declared existing full-history reference')
 rr=records(directory/'predictions.jsonl');c.require(set(rr)==set(full),'Full-history reference missing/extra UIDs')
 for uid,row in rr.items():
  metrics.validate_probability(row,len(full[uid]['options']))
  c.require(row['model']==policy and row['domain']==full[uid]['domain'] and row['task']==full[uid]['task'] and
   row['context_audit']['native_input_ids_sha256']==alignment[uid]['full_native_input_ids_sha256'],'Full-history reference native UID/model map differs')
 return [directory/'predictions.jsonl'],rr,{str(directory/'COMPLETE'):c.sha(directory/'COMPLETE'),str(directory/'PREDICTIONS_COMPLETE'):c.sha(directory/'PREDICTIONS_COMPLETE')}


def proper_contrast(inputs,labels,empty_paths,full_paths):
 # The existing kernels are reused; their run() same-input eligibility is not.
 a=proper.losses(inputs,labels,empty_paths);b=proper.losses(inputs,labels,full_paths);groups=defaultdict(list);result={}
 for uid,row in inputs.items():
  groups[('domain',row['domain'])].append(uid);groups[('task',row['domain']+'/'+row['task'])].append(uid)
 for (level,name),uids in sorted(groups.items()):
  uids.sort();result[level+':'+name]={}
  for metric in (('nll','brier') if level=='domain' else ('nll','brier','rps','expected_mae')):
   if not all(metric in a[u] and metric in b[u] for u in uids):continue
   ss=(c.SEED+int(hashlib.sha256((level+name+metric).encode()).hexdigest()[:8],16))%2**32
   result[level+':'+name][metric]=proper.cluster_difference([str(inputs[u]['user_id']) for u in uids],[a[u][metric] for u in uids],[b[u][metric] for u in uids],resamples=c.RESAMPLES,seed=ss)
 return result


def run(data=c.DATA,compiled=c.COMPILED,prediction_root=c.OUT/'predictions',out=c.OUT/'statistics'):
 data,compiled,out=map(lambda p:Path(p).resolve(),(data,compiled,out))
 manifest=verify_data(data);verify_cache(compiled)
 full=records(c.INPUTS);empty=records(data/'inputs.jsonl');alignment=records(data/'alignment.jsonl')
 bridge=intervention_bridge(full,empty,alignment);sources=c.sources();evidence={}
 recipe=dict(schema=SCHEMA,source_sha256=sources,seed=c.SEED,resamples=c.RESAMPLES,rows=c.N,policies=list(c.POLICIES),
  contrasts=[p+'_empty minus '+p+'_full' for p in c.POLICIES],delta='empty minus same-policy full',
  data_manifest_sha256=c.sha(data/'manifest.json'),compiled_condition_sha256=c.sha(compiled/'ABLATION_COMPLETE.json'),
  response_ci='frozen compare_baselines.paired_ci: domain Accuracy/task-equal F1/within-task expected Pearson',
  proper_ci='frozen proper_score_comparison.losses+cluster_difference: NLL/Brier per domain/task; task RPS/expectedMAE when defined; 1000 seed20261022 hashed-group stream',
  intervention=bridge)
 paths={};predictions={}
 # Every policy/condition must be complete before any label bytes are opened.
 for policy in c.POLICIES:
  for condition,loader in (('empty',lambda:verify_empty_policy(policy,compiled,prediction_root,empty)),('full',lambda:verify_full_policy(policy,full,alignment))):
   pp,rr,ee=loader();key=policy+'_'+condition;paths[key]=pp;predictions[key]=rr;evidence.update(ee)
 c.require(c.sha(c.INPUTS)==manifest['source_input_sha256'] and c.sha(c.READY)==manifest['source_ready_sha256'],'Original full-history input provenance changed')
 ready=c.read(c.READY);c.require(Path(ready['labels']['path']).resolve()==c.LABELS.resolve(),'Unregistered label sidecar')
 eligibility=dict(schema=SCHEMA+'_eligibility',status='PASS',recipe=recipe,all_four_conditions_complete=True,labels_opened=False,
  prediction_completion_evidence_sha256=evidence,context_bridge=bridge)
 out.mkdir(parents=True,exist_ok=True);c.stable(out/'ELIGIBLE_BEFORE_GT.json',eligibility)
 # This is the first label-sidecar read, after full prediction validation above.
 c.require(c.sha(c.LABELS)==ready['labels']['sha256'],'Unsealed original GT sidecar')
 labels=comparison.load_labels(c.LABELS);c.require(set(labels)==set(full),'Scoring GT does not cover complete fixed cohort')
 if (out/'COMPLETE.json').exists():
  seal=sealed_files(out,'COMPLETE.json',SCHEMA+'_seal');result=c.read(out/'comparison.json')
  c.require(result['recipe']==recipe and result['eligibility_sha256']==c.sha(out/'ELIGIBLE_BEFORE_GT.json'),'Changed completed ablation recipe')
  return result
 result=dict(schema=SCHEMA,status='PASS',recipe=recipe,entries={},paired_response={},paired_probability={},boundaries=list(c.BOUNDARIES),
  eligibility_sha256=c.sha(out/'ELIGIBLE_BEFORE_GT.json'),labels_opened_only_after_all_prediction_seals=True,
  evidence_sha256={**evidence,str(c.INPUTS):c.sha(c.INPUTS),str(c.LABELS):c.sha(c.LABELS),str(data/'COMPLETE.json'):c.sha(data/'COMPLETE.json'),str(compiled/'ABLATION_COMPLETE.json'):c.sha(compiled/'ABLATION_COMPLETE.json')})
 arrays={}
 for key,pp in paths.items():
  inp=data/'inputs.jsonl' if key.endswith('_empty') else c.INPUTS
  result['entries'][key]=dict(metrics=metrics.score(inp,c.LABELS,pp),input_scope='empty_visible_history' if key.endswith('_empty') else 'frozen_full_visible_history')
  arrays[key]=comparison.cohort_arrays(full,labels,predictions[key])
 for policy in c.POLICIES:
  key=policy+'_empty minus '+policy+'_full'
  result['paired_response'][key]=comparison.paired_ci(arrays[policy+'_empty'],arrays[policy+'_full'],resamples=c.RESAMPLES,seed=c.SEED)
  result['paired_probability'][key]=proper_contrast(full,labels,paths[policy+'_empty'],paths[policy+'_full'])
 c.verify_sources(sources);c.stable(out/'comparison.json',result)
 c.stable(out/'COMPLETE.json',dict(schema=SCHEMA+'_seal',status='PASS',files_sha256={n:c.sha(out/n) for n in ('ELIGIBLE_BEFORE_GT.json','comparison.json')},scientific_status='PASS',fixed_all_arms_reported=True))
 return result


def main(argv=None):
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,default=c.DATA);p.add_argument('--compiled',type=Path,default=c.COMPILED);p.add_argument('--prediction-root',type=Path,default=c.OUT/'predictions');p.add_argument('--out',type=Path,default=c.OUT/'statistics')
 a=p.parse_args(argv);run(a.data,a.compiled,a.prediction_root,a.out)
 print(json.dumps({'status':'PASS','out':str(a.out)}))


if __name__=='__main__':main()
