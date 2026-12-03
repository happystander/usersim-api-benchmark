"""Gold-blind uniform and per-visible-history Laplace(alpha=1) predictions.

Generation opens inputs only. Labels are read only after predictions are sealed,
and solely by scoring. Positive-only MIND click histories cannot identify CTR.
"""
from __future__ import annotations
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
import sys
from prepare_benchmark import digest, jhash, require, rows, write_json

ALPHA = 1.0
RATING_DOMAINS={'amazon_movies','amazon_books','google_local_2021_new_york','movielens'}

def ratio_index(ratio):
    require(math.isfinite(ratio) and ratio>=0,'Invalid historical watch ratio')
    if ratio==0:return 0
    for i,cut in enumerate((.25,.5,.9,1.),1):
        if ratio<cut:return i
    return 5

def history_indices(row):
    domain,task=row['domain'],row['task'];values=row['option_values'];result=[];skipped=0
    if domain=='mind':return [],len(row['history_lines']),'unsupported_positive_click_history_without_nonclick_exposure_denominator'
    for line in row['history_lines']:
        try:
            if domain in RATING_DOMAINS:
                item=json.loads(line)
                value=item['rating'] if isinstance(item,dict) else item[-1]
                result.append(values.index(value))
            elif domain=='tenrec':
                found=re.fullmatch(r'Video .*? \| type code .*? \| actions: (.*?) \| watch count .*',line)
                require(found is not None,'Unrecognized historical Tenrec row')
                actions={x.strip() for x in re.split('[,+ ]+',found.group(1)) if x.strip() and x!='none'}
                require(actions<={'click','like','follow','share'},'Unknown Tenrec action')
                result.append(int(task in actions))
            elif domain=='kuairec':
                record=json.loads(line);result.append(ratio_index(float(record[2][1])))
            elif domain=='kuairand':
                record=json.loads(line);past=record[2]
                if task=='like':idx=int(past[1])
                elif task=='click_or_valid_play':idx=int(past[0])
                elif task=='long_view':idx=int(past[6])
                else:
                    found=re.search(r'duration_ms=(\d+(?:\.\d+)?)',record[1]);require(found is not None,'Missing historical duration')
                    duration=float(found.group(1));play=float(past[7]);require(duration>0 and play>=0,'Invalid historical playback')
                    if task=='watch_ratio':idx=ratio_index(play/duration)
                    elif task=='complete_view':idx=int(play>=duration)
                    elif task=='short_view':idx=int(play<min(3000.,duration))
                    else:raise ValueError('Unsupported KuaiRand action')
                result.append(idx)
            elif domain=='kuaisar':
                record=json.loads(line);past=record['past_response']
                if task in past:result.append(int(past[task]))
                elif task=='watch_ratio':result.append(ratio_index(float(past['watch_ratio_raw'])))
                elif task=='watch_time':
                    value=float(past['watch_time_raw']);result.append(0 if value==0 else 1 if value<3000 else 2 if value<7000 else 3 if value<18000 else 4 if value<60000 else 5)
                else:raise ValueError('Unsupported KuaiSAR action')
            else:return [],len(row['history_lines']),'unsupported_domain'
        except (ValueError,KeyError,IndexError,TypeError,json.JSONDecodeError):
            skipped+=1
    require(all(type(i) is int and 0<=i<len(row['options']) for i in result),'History value outside task option set')
    return result,skipped,None if result else 'unsupported_no_parseable_visible_history'

def predict(row,model):
    require(model in ('uniform','history_empirical_laplace1'),'Unknown probability baseline')
    k=len(row['options']);counts=[0]*k;used=skipped=0;reason=None
    if model=='uniform':p=[1./k]*k
    else:
        indices,skipped,reason=history_indices(row);used=len(indices)
        if reason:p=None
        else:
            for i in indices:counts[i]+=1
            p=[(n+ALPHA)/(used+ALPHA*k) for n in counts]
    return {'row_uid':row['row_uid'],'probabilities':p,
       'prediction_index':None if p is None else max(range(k),key=lambda i:p[i]),'model':model,
       'status':'unsupported' if reason else 'ok','unsupported_reason':reason,
       'context_audit':{'history_used':used,'history_rows_skipped':skipped,'history_histogram':counts,
          'alpha_fixed':ALPHA if model!='uniform' else None,'generation_reads_labels':False,
          'history_input_sha256':jhash(row['history_lines'])}}

def generate(data,out):
    data,out=Path(data).resolve(),Path(out).resolve();out.mkdir(parents=True,exist_ok=True)
    source=data/'test/inputs.jsonl';ready=json.loads((data/'test/READY.json').read_text())
    require(digest(source)==ready['inputs']['sha256'],'Inputs not sealed')
    require(not (out/'PREDICTIONS_COMPLETE').exists(),'Refuse to overwrite sealed predictions')
    paths={m:out/(m+'.predictions.jsonl') for m in ('uniform','history_empirical_laplace1')}
    handles={m:p.open('w') for m,p in paths.items()};counts=Counter();unsupported=Counter();seen=set()
    try:
        for row in rows(source):
            require(row['row_uid'] not in seen,'Repeated test UID');seen.add(row['row_uid']);counts[row['domain']]+=1
            require('label_index' not in row and '_provenance' not in row,'Gold in input')
            for m,h in handles.items():
                record=predict(row,m)
                if record['status']=='unsupported':unsupported[(row['domain'],row['task'],record['unsupported_reason'])]+=1
                h.write(json.dumps(record,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')
    finally:
        for h in handles.values():h.close()
    require(len(seen)==ready['rows'],'Missing test queries')
    config={'schema':'usersim_history_priors_v1','implementation_revision':'logged_long_view_v2','alpha':ALPHA,'alpha_fit':False,'data_inputs_sha256':digest(source),
            'rows':len(seen),'domains':dict(counts),'unsupported':[{'domain':a,'task':b,'reason':c,'rows':n} for (a,b,c),n in unsupported.items()],
            'prediction_files':{m:{'path':str(p),'sha256':digest(p)} for m,p in paths.items()},
            'source_sha256':{str(Path(__file__).resolve()):digest(__file__),str(Path(__file__).with_name('prepare_benchmark.py').resolve()):digest(Path(__file__).with_name('prepare_benchmark.py'))},
            'test_labels_read_before_prediction_seal':False,'balanced_sampling_warning':'History frequency is individual past feedback; evaluation cohorts are artificially class-balanced and are not natural-population calibration.'}
    write_json(out/'run_config.json',config);write_json(out/'PREDICTIONS_COMPLETE',{'run_config_sha256':digest(out/'run_config.json'),'files':config['prediction_files']})
    print(json.dumps({'status':'PREDICTIONS_SEALED','rows':len(seen),'out':str(out),'unsupported':config['unsupported']}),flush=True)
    return config

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,default=Path('/data3/lyq/usersim_baselines_20261022/runs/data'));ap.add_argument('--out',type=Path,default=Path('/data3/lyq/usersim_baselines_20261022/runs/history_priors'));a=ap.parse_args();generate(a.data,a.out)
