"""Import original v8 seven-domain zero-shot predictions, reusing strict converter.

The old rating schema omits option strings/task. Its rating_values, sealed cache
manifest and per-row native-input SHA prove the same canonical option ordering.
No legacy label/correct/NLL affects the converted probability distribution.
"""
from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path
from prepare_benchmark import ROOT,digest,jhash,rows,require,write_json
from import_reference_predictions import convert_record
from metrics import score

SOURCES={'rating':ROOT/'runs/decider_stage2_step2000_hist50_ood_20260929/base',
         'usersim':ROOT/'runs/decider_usersim_ood4_sft_epoch1_20261009/base_zero_shot'}

def normalize_old_rating(old,inp):
    if inp['task']!='rating':return old
    values=old['rating_values'];require(values==inp['option_values'],'Old rating scale changed')
    options=[format(v,'g') for v in values];require(options==inp['options'],'Old canonical rating options disagree')
    out=dict(old)
    for key,value in [('options',options),('task',inp['domain']),('option_values',values),('ordered',True)]:
        if key in out:require(out[key]==value,'Old provided rating semantics disagree')
        else:out[key]=value
    return out

def run(data,out):
    data,out=Path(data).resolve(),Path(out).resolve();out.mkdir(parents=True,exist_ok=True)
    require(not (out/'PREDICTIONS_COMPLETE').exists(),'Refuse to overwrite imported zero-shot')
    ready=json.loads((data/'test/READY.json').read_text());input_path=data/'test/inputs.jsonl';require(digest(input_path)==ready['inputs']['sha256'],'Changed unified test inputs')
    fields=['row_uid','domain','task','options','option_values','ordered','metadata_sanitized'];inputs={r['row_uid']:{k:r[k] for k in fields} for r in rows(input_path)}
    seen=set();counts=Counter();pins={};stages={};pred=out/'predictions.jsonl'
    with pred.open('w') as f:
        for kind,directory in SOURCES.items():
            config=json.loads((directory/'run_config.json').read_text());seal=json.loads((directory/'COMPLETE').read_text())
            require(jhash(config)==seal['config_sha256'],'Old zero-shot config seal differs')
            require(config['adapter'] is None and config['base']['revision']=='7789eb65d5cf519737608e218fa88819bddea0af','Old model is not unadapted originalv8')
            require(config['base']['files_sha256']['model.safetensors']=='49ca58057fd0cc34a70ffdbf5b8353659868a551fdcf1d3c395693041db1d588','Different original model weights')
            cache=Path(config['cache']);require(digest(cache/'manifest.json')==config['cache_manifest_sha256'],'Old zero-shot context cache changed')
            require(config['n_questions']==seal['n_questions']==(16495 if kind=='rating' else 15200),'Old zero-shot count mismatch')
            for name in ('predictions.jsonl','run_config.json','COMPLETE'):
                p=directory/name;sha=digest(p)
                if name in seal['files_sha256']:require(sha==seal['files_sha256'][name],'Old zero-shot prediction payload changed')
                pins[str(p.resolve())]={'sha256':sha,'bytes':p.stat().st_size}
            stages[kind]={'cache':str(cache),'cache_manifest_sha256':config['cache_manifest_sha256'],'adapter':None,'base_revision':config['base']['revision']}
            n=0
            for old in rows(directory/'predictions.jsonl'):
                uid=old['id'];require(uid in inputs and uid not in seen,'Extra or repeated oldzero UID');inp=inputs[uid]
                normalized=normalize_old_rating(old,inp);record=convert_record(normalized,inp,'decider_v8_zero')
                record['context_audit']['old_rating_schema_normalized_without_GT']=kind=='rating'
                f.write(json.dumps(record,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n');seen.add(uid);counts[inp['domain']]+=1;n+=1
            require(n==config['n_questions'],'Incomplete oldzero stage')
    require(seen==set(inputs) and len(seen)==31695,'Missing oldzero domains or UIDs')
    config={'schema':'usersim_reference_import_v1','model':'decider_v8_zero','rows':len(seen),'domains':dict(counts),'sources':pins,'stages':stages,'adapter':None,
       'inputs_sha256':digest(input_path),'prediction_sha256':digest(pred),'source_sha256':{str(Path(__file__).resolve()):digest(__file__),str(Path(__file__).with_name('import_reference_predictions.py').resolve()):digest(Path(__file__).with_name('import_reference_predictions.py'))},
       'new_labels_opened_during_conversion':False,'context_equivalence':'Exact sealed cache manifest/native input SHA/UID/rating scale/options for all31695 rows; never mix old30000 rating cohort.',
       'legacy_embedded_GT_fields':'Ignored; output probabilities and argmax copied, finite log-softmax from raw logits verified by shared converter.'}
    write_json(out/'run_config.json',config);write_json(out/'PREDICTIONS_COMPLETE',{'run_config_sha256':digest(out/'run_config.json'),'predictions_sha256':digest(pred)})
    m=score(input_path,data/'test/labels.jsonl',[pred]);write_json(out/'metrics.json',m)
    write_json(out/'COMPLETE',{'status':'PASS','run_config_sha256':digest(out/'run_config.json'),'prediction_seal_sha256':digest(out/'PREDICTIONS_COMPLETE'),'metrics_sha256':digest(out/'metrics.json')})
    print(json.dumps({'status':'PASS','model':'decider_v8_zero','rows':len(seen),'domains':m['domains'],'out':str(out)}),flush=True)
    return m

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,default=Path('/data3/lyq/usersim_baselines_20261022/runs/data'));ap.add_argument('--out',type=Path,default=Path('/data3/lyq/usersim_baselines_20261022/runs/reference_models/decider_v8_zero'));a=ap.parse_args();run(a.data,a.out)
