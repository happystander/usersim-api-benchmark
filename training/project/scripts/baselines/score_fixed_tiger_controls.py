#!/usr/bin/env python3
"""Separate CPU GT join for sealed generic TIGER-pool reranking controls."""
from __future__ import annotations
import argparse
from collections import defaultdict
import importlib.util
import json
import math
from pathlib import Path

import numpy as np

SPEC=importlib.util.spec_from_file_location('fixed_tiger_inference',Path(__file__).with_name('rerank_fixed_tiger.py'))
core=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(core)
require,read,sha,rows,atomic=core.require,core.read,core.sha,core.rows,core.atomic
KEYS=('recall_at_1','recall_at_5','recall_at_10','ndcg_at_5','ndcg_at_10','mrr_at_10')


def verify_payload(directory):
    directory=Path(directory).resolve();seal=read(directory/'COMPLETE')
    require(seal['status']=='PASS','Incomplete prediction artifact')
    for name,expected in seal['files_sha256'].items():
        p=(directory/name).resolve();require(p.is_relative_to(directory) and sha(p)==expected,'Changed sealed prediction '+name)
    return seal


def references(domain,variant):
    return {'decider_sft4375':core.ROOT/'runs/sidreasoner_tiger_prior_soft_20261018/eval'/domain/'sft'/variant/'epoch0/test',
        'decider_joint_rl4':core.ROOT/'runs/sidreasoner_joint_rl4_20261021_v2/eval/epoch4/tiger_sid'/domain/variant/'test'}


def verify_reference(directory,name,inputs,native):
    directory=Path(directory).resolve();verify_payload(directory)
    cfg=read(directory/'run_config.json');progress=cfg['adapter']['progress']
    require(progress['update']==(4375 if name=='decider_sft4375' else 10360) and
        progress['epoch']==(1 if name=='decider_sft4375' else 4),'Wrong historical comparison checkpoint')
    expected='74e66777775fc1b3c811a7564dc46b6481170b6c3075392576d78d5e473051be' if name=='decider_sft4375' else '94cad9a662e6dd5225d3cde8d85d32f3e25a0bb4e28e464be6538681a9d59014'
    require(cfg['adapter']['files_sha256']['adapter_model.safetensors']==expected,'Historical model identity differs')
    result=list(rows(directory/'predictions.jsonl'));require(len(result)==len(inputs)==len(native),'Reference denominator differs')
    for row,inp,source in zip(result,inputs,native):
        require(row['sample_id']==inp['sample_id'] and all(row.get(k)==v for k,v in source.items()),
            'Reference UID/pool/history/prompt differs')
        require(set(row['reranked_item_ids'])==set(inp['audit']['original_candidate_sids']) and
            len(row['reranked_item_ids'])==10,'Historical reference changed candidate pool')
    return result,{'status':'PASS','directory':str(directory),'complete_sha256':sha(directory/'COMPLETE'),
        'predictions_sha256':sha(directory/'predictions.jsonl'),'checkpoint_step':progress['update'],
        'adapter_model_sha256':expected,'uid_pool_history_prompt_equal':True}


def rank_values(order,target):
    rank=order.index(target)+1 if target in order else None
    return np.array([float(rank is not None and rank<=1),float(rank is not None and rank<=5),
        float(rank is not None and rank<=10),1/math.log2(rank+1) if rank and rank<=5 else 0.,
        1/math.log2(rank+1) if rank and rank<=10 else 0.,1/rank if rank else 0.],dtype=np.float64)


def bootstrap_delta(values,users,resamples=2000,seed=42):
    require(resamples>=1,'Bootstrap count must be positive');groups=defaultdict(list)
    for index,user in enumerate(users):groups[str(user)].append(index)
    grouped=list(groups.values());sums=np.stack([values[indices].sum(0) for indices in grouped]);counts=np.array(list(map(len,grouped)))
    rng=np.random.default_rng(seed);samples=[]
    for _ in range(resamples):
        selected=rng.integers(0,len(grouped),size=len(grouped))
        samples.append(sums[selected].sum(0)/counts[selected].sum())
    limits=np.quantile(samples,[.025,.975],axis=0)
    return {'resamples':resamples,'seed':seed,'unit':'paired global user_id clusters; query-weighted mean',
        'n_users':len(grouped),'intervals':{key:{'low':float(limits[0,i]),'high':float(limits[1,i])} for i,key in enumerate(KEYS)}}


def metrics_for_orders(model_orders,labels,resamples=2000):
    require(labels and all(len(v)==len(labels) for v in model_orders.values()),'Metric denominator differs')
    matrices={name:np.stack([rank_values(order,gold['target_sid']) for order,gold in zip(orders,labels)])
        for name,orders in model_orders.items()}
    for name,orders in model_orders.items():
        for base,new in zip(model_orders['tiger'],orders):
            require(len(base)==len(set(base))==len(new)==len(set(new))==10 and set(base)==set(new),'Reranker altered Top10 pool')
        require(np.array_equal(matrices['tiger'][:,2],matrices[name][:,2]),'R@10 changed for fixed candidate pool')
    users=[g['user_id'] for g in labels]
    summary={name:{key:float(matrix[:,i].mean()) for i,key in enumerate(KEYS)} for name,matrix in matrices.items()}
    deltas={name:{'point':{key:float((matrix-matrices['tiger'])[:,i].mean()) for i,key in enumerate(KEYS)},
        'bootstrap95':bootstrap_delta(matrix-matrices['tiger'],users,resamples)} for name,matrix in matrices.items() if name!='tiger'}
    return {'n_questions':len(labels),'metric_unit':'author_sid_exact_match','models':summary,'delta_vs_tiger':deltas,
        'gt_absent_count':int((matrices['tiger'][:,2]==0).sum()),'pool_recall_invariant':True},matrices


def score(args):
    inputs_dir=Path(args.inputs).resolve();evaluation=Path(args.evaluation).resolve();out=Path(args.out).resolve()
    require(not out.exists(),'Refusing to overwrite comparison metrics')
    # Audit all predictions and their immutable model/inputs before any GT read.
    manifest,seal=core.sealed(inputs_dir);require(seal['inputs_sha256']==sha(inputs_dir/'inputs.jsonl'),'Changed prepared inputs')
    require(manifest['production_result_eligible'],'Smoke output is excluded from formal comparison')
    require(manifest['split']=='test' and manifest['variant'] in ('A','C') and
        manifest['n_questions']==core.COUNTS[manifest['domain']]['test'],'Need the complete registered test denominator')
    verify_payload(evaluation);cfg=read(evaluation/'config.json');input_rows=list(rows(inputs_dir/'inputs.jsonl'))
    require(cfg['input_manifest_sha256']==sha(inputs_dir/'manifest.json') and cfg['production_result_eligible'],
        'Prediction input/eligibility differs')
    require(all(cfg[key]==manifest[key] for key in ('domain','split','variant','n_questions')),
        'Prediction cohort identity differs')
    model_keys=[key for key,spec in core.MODELS.items() if spec['repo']==cfg['model']['repo']]
    require(len(model_keys)==1 and cfg['source_sha256']==sha(core.__file__) and
        cfg['model']==core.model_identity(model_keys[0]),'Prediction model/source differs')
    predictions=list(rows(evaluation/'predictions.jsonl'));require(len(predictions)==len(input_rows)==manifest['n_questions'],'Prediction cohort differs')
    for inp,pred in zip(input_rows,predictions):
        record=dict(pred);expected=record.pop('record_sha256')
        require(core.digest(record)==expected and pred==core.output_record(inp,pred['logits'],core.digest(cfg)),
            'Prediction record/UID/pool/probability differs')
    native_dir=Path(manifest['source_evidence']['native/COMPLETE']['path']).parent
    require(sha(native_dir/'COMPLETE')==manifest['source_evidence']['native/COMPLETE']['sha256'],
        'Historical native COMPLETE changed')
    nm,_=core.sealed(native_dir);native=list(rows(native_dir/'records.jsonl'))
    require(sha(native_dir/'records.jsonl')==manifest['source_evidence']['native/records.jsonl']['sha256'],
        'Historical native cohort changed')
    ref_records={};ref_evidence={}
    if manifest['split']=='test':
        for name,path in references(manifest['domain'],manifest['variant']).items():
            try:ref_records[name],ref_evidence[name]=verify_reference(path,name,input_rows,native)
            except (ValueError,FileNotFoundError,KeyError) as exc:
                ref_evidence[name]={'status':'NA','reason':str(exc),'directory':str(path)}
    labeldir=Path(args.labels).resolve();lm,_=core.sealed(labeldir)
    require(lm['schema']=='sidreasoner_rerank_labels_v1' and lm['n_questions']==len(input_rows) and
        lm['native_manifest_sha256']==nm['baseline_native_manifest_sha256'],'Labels bind a different cohort')
    labelpath=(labeldir/lm['labels_file']).resolve();require(labelpath.is_relative_to(labeldir) and sha(labelpath)==lm['labels_sha256'],'Changed independent labels')
    labels=list(rows(labelpath));require(len(labels)==len(input_rows),'Label denominator differs')
    for inp,label in zip(input_rows,labels):
        require(all(inp[k]==label[k] for k in ('sample_id','domain','user_id','split')),'Label/UID sequence differs')
    name='qwen3_reranker_06b' if cfg['model']['repo']=='Qwen/Qwen3-Reranker-0.6B' else 'bge_reranker_v2_m3'
    orders={'tiger':[r['audit']['original_candidate_sids'] for r in input_rows],name:[r['reranked_item_ids'] for r in predictions],
        **{key:[r['reranked_item_ids'] for r in values] for key,values in ref_records.items()}}
    result,matrices=metrics_for_orders(orders,labels,args.resamples)
    result.update(schema='generic_fixed_tiger_comparison_v1',status='PASS',domain=manifest['domain'],split=manifest['split'],
        variant=manifest['variant'],generic_control=name,comparators=ref_evidence,
        input_manifest_sha256=sha(inputs_dir/'manifest.json'),prediction_complete_sha256=sha(evaluation/'COMPLETE'),
        labels_manifest_sha256=sha(labeldir/'manifest.json'),scorer_sha256=sha(__file__),
        interpretation='Secondary recommendation reranking only. General text relevance model; no simulator calibration claim; no test prompt/temperature/model selection.')
    users=[r['user_id'] for r in labels]
    result['control_minus_decider']={key:{'point':{metric:float((matrices[name]-matrix)[:,i].mean()) for i,metric in enumerate(KEYS)},
        'bootstrap95':bootstrap_delta(matrices[name]-matrix,users,args.resamples)} for key,matrix in matrices.items() if key.startswith('decider_')}
    out.mkdir(parents=True);atomic(out/'metrics.json',result)
    with (out/'per_query.jsonl').open('w') as f:
        for i,label in enumerate(labels):
            f.write(json.dumps({**{k:label[k] for k in ('sample_id','domain','user_id','target_sid')},
                'models':{key:{metric:float(matrix[i,j]) for j,metric in enumerate(KEYS)} for key,matrix in matrices.items()}},ensure_ascii=False)+'\n')
    atomic(out/'COMPLETE',{'status':'PASS','files_sha256':{n:sha(out/n) for n in ('metrics.json','per_query.jsonl')}})
    print(json.dumps({'status':'PASS','n_questions':len(labels),'out':str(out)}),flush=True)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('inputs','evaluation','labels','out'):p.add_argument('--'+name,required=True)
    p.add_argument('--resamples',type=int,default=2000);score(p.parse_args(argv))


if __name__=='__main__':main()
