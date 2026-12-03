"""Convert sealed historical Decider predictions to the common response schema.

Conversion uses only allowlisted prediction and input identity fields. Legacy
embedded answers/correct/NLL/metadata feedback are ignored. Fresh label sidecars
are opened exclusively by the scorer after PREDICTIONS_COMPLETE is written.
"""
from __future__ import annotations
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import numpy as np
from prepare_benchmark import ROOT,digest,require,rows,write_json
from metrics import score

SOURCES={
 'sft4375':ROOT/'runs/sidreasoner_tiger_prior_soft_20261018/ood_baseline',
 'joint_rl4':ROOT/'runs/sidreasoner_joint_rl4_20261021_v2/ood/epoch4',
}
DEFAULT_DATA=Path('/data3/lyq/usersim_baselines_20261022/runs/data')

def convert_record(old,inp,model):
    require(old['id']==inp['row_uid'] and old['domain']==inp['domain'],'Legacy UID/domain mismatch')
    expected_task=inp['domain'] if inp['task']=='rating' else inp['task']
    require(old['task']==expected_task,'Legacy task is not the fixed rating-domain mapping')
    for key in ('options','option_values','ordered'):
        require(old[key]==inp[key],f'Legacy option semantics mismatch: {key}')
    require(old['input_ids_sha256']==inp['metadata_sanitized']['native_input_ids_sha256'],'Legacy native input SHA differs')
    x=np.asarray(old['logits'],dtype=float);p=old['probabilities'];k=len(inp['options'])
    require(x.shape==(k,) and np.all(np.isfinite(x)),'Nonfinite legacy logits')
    maximum=float(np.max(x));log_z=maximum+math.log(float(np.exp(x-maximum).sum()));lp=x-log_z
    require(len(p)==k and all(type(a) in (int,float) and math.isfinite(a) and 0<=a<=1 for a in p),'Invalid legacy probabilities')
    require(abs(sum(p)-1)<2e-5 and np.max(np.abs(np.exp(lp)-p))<2e-5,'Legacy probabilities differ from raw logit softmax')
    pred=int(np.argmax(p));require(old['prediction']==pred,'Changed canonical legacy argmax')
    return {'row_uid':inp['row_uid'],'domain':inp['domain'],'task':inp['task'],'model':model,'status':'ok',
            'probabilities':p,'log_probabilities':lp.tolist(),'prediction_index':pred,
            'context_audit':{'native_input_ids_sha256':old['input_ids_sha256'],'historical_prediction_import':True,
              'rating_task_mapping':'source domain name -> common rating' if inp['task']=='rating' else None,
              'legacy_embedded_GT_correct_nll_ignored':True}}

def convert(model,data=DEFAULT_DATA,out=None):
    data=Path(data).resolve();out=Path(out or data.parent/'reference_models'/model).resolve();out.mkdir(parents=True,exist_ok=True)
    require(not (out/'PREDICTIONS_COMPLETE').exists(),'Refuse to overwrite sealed reference conversion')
    ready=json.loads((data/'test/READY.json').read_text());input_path=data/'test/inputs.jsonl'
    require(digest(input_path)==ready['inputs']['sha256'],'Common test input changed')
    fields=['row_uid','domain','task','options','option_values','ordered','metadata_sanitized']
    inputs={}
    for row in rows(input_path):
        require(row['row_uid'] not in inputs,'Repeated exported UID');inputs[row['row_uid']]={k:row[k] for k in fields}
    seen=set();counts=Counter();pins={};stages={};destination=out/'predictions.jsonl'
    with destination.open('w') as f:
        for kind in ('rating','usersim'):
            directory=SOURCES[model]/kind;seal=json.loads((directory/'COMPLETE').read_text())
            require(seal['status']=='PASS','Historical inference incomplete')
            for name in ('run_config.json','predictions.jsonl'):
                p=directory/name;sha=digest(p);require(seal['files_sha256'][name]==sha,'Historical inference seal changed');pins[str(p)]={'sha256':sha,'bytes':p.stat().st_size}
            pins[str(directory/'COMPLETE')]={'sha256':digest(directory/'COMPLETE')}
            config=json.loads((directory/'run_config.json').read_text());stages[kind]={'cache':config['cache'],'cache_manifest_sha256':config['cache_manifest_sha256'],'adapter':config['adapter']}
            require(digest(Path(config['cache'])/'manifest.json')==config['cache_manifest_sha256'],'Historical cache identity changed')
            n=0
            for old in rows(directory/'predictions.jsonl'):
                uid=old['id'];require(uid in inputs and uid not in seen,'Extra/repeated historical prediction')
                inp=inputs[uid];record=convert_record(old,inp,model);seen.add(uid);counts[inp['domain']]+=1;n+=1
                f.write(json.dumps(record,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')
            require(n==seal['n_questions']==config['n_questions'],'Historical stage coverage incomplete')
    require(seen==set(inputs) and len(seen)==ready['rows'],'Missing reference test queries')
    config={'schema':'usersim_reference_import_v1','model':model,'rows':len(seen),'domains':dict(counts),'sources':pins,'stages':stages,
       'inputs_sha256':digest(input_path),'prediction_sha256':digest(destination),'source_sha256':digest(__file__),
       'new_labels_opened_during_conversion':False,'legacy_embedded_GT_fields':'Present in original JSON; ignored by allowlist conversion and never used to choose/alter probabilities.',
       'probability_policy':'Preserve original probabilities/argmax; derive finite log_probabilities from original logits atT1 after verifying softmax agreement; no calibration.'}
    write_json(out/'run_config.json',config);write_json(out/'PREDICTIONS_COMPLETE',{'run_config_sha256':digest(out/'run_config.json'),'predictions_sha256':digest(destination)})
    # Only this boundary opens the new score-only GT sidecar.
    metric=score(input_path,data/'test/labels.jsonl',[destination]);write_json(out/'metrics.json',metric)
    write_json(out/'COMPLETE',{'run_config_sha256':digest(out/'run_config.json'),'prediction_seal_sha256':digest(out/'PREDICTIONS_COMPLETE'),'metrics_sha256':digest(out/'metrics.json')})
    print(json.dumps({'model':model,'rows':len(seen),'domains':metric['domains'],'complete':str(out)},ensure_ascii=False),flush=True)
    return metric

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--model',choices=(*SOURCES,'all'),default='all');ap.add_argument('--data',type=Path,default=DEFAULT_DATA);ap.add_argument('--out',type=Path);a=ap.parse_args()
    for model in SOURCES if a.model=='all' else [a.model]:convert(model,a.data,None if a.out is None else a.out/model)
