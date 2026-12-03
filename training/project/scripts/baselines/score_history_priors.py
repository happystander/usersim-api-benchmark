"""Score sealed history-prior predictions only; never participates in fitting."""
from __future__ import annotations
import argparse
from collections import Counter
import itertools
import json
from pathlib import Path
from prepare_benchmark import digest,rows,require,write_json
from metrics import score

def run(data,out):
    data,out=Path(data),Path(out)
    seal=json.loads((out/'PREDICTIONS_COMPLETE').read_text());config=json.loads((out/'run_config.json').read_text())
    require(seal['run_config_sha256']==digest(out/'run_config.json'),'Unsealed probability recipe')
    for spec in config['prediction_files'].values():require(digest(spec['path'])==spec['sha256'],'Changed gold-blind predictions')
    uniform=score(data/'test/inputs.jsonl',data/'test/labels.jsonl',[out/'uniform.predictions.jsonl'])
    write_json(out/'uniform.metrics.json',uniform)
    # Smaller per-domain copies keep each scorer's memory bounded. They preserve
    # every row in that domain; an unsupported row blocks that entire cohort.
    directories={};handles={};unsupported=Counter();counts=Counter()
    try:
        streams=[rows(data/'test/inputs.jsonl'),rows(data/'test/labels.jsonl'),rows(out/'history_empirical_laplace1.predictions.jsonl')]
        for inp,lab,pred in itertools.zip_longest(*streams):
            require(None not in (inp,lab,pred),'Prediction/label count mismatch')
            require(inp['row_uid']==lab['row_uid']==pred['row_uid'],'UID alignment changed')
            domain=inp['domain'];counts[domain]+=1
            if pred['status']=='unsupported':unsupported[domain]+=1
            if domain not in handles:
                directory=out/'scoring_cohorts'/domain;directory.mkdir(parents=True,exist_ok=True);directories[domain]=directory
                handles[domain]=[(directory/n).open('w') for n in ('inputs.jsonl','labels.jsonl','predictions.jsonl')]
            # Context cannot affect scoring. Keep semantic/schema fields only,
            # avoiding another large copy of the already pinned prompt payload.
            small={k:inp[k] for k in ('row_uid','domain','task','user_id','options','option_values','ordered')}
            for handle,value in zip(handles[domain],(small,lab,pred)):handle.write(json.dumps(value,ensure_ascii=False,separators=(',',':'))+'\n')
    finally:
        for h in handles.values():
            for f in h:f.close()
    results={}
    for domain,directory in directories.items():
        if unsupported[domain]:results[domain]={'status':'unsupported','n_questions':counts[domain],'unsupported_rows':unsupported[domain],'reason':'Not all rows have identifiable historical response probabilities; no selective-row metrics reported.'}
        else:
            metrics=score(directory/'inputs.jsonl',directory/'labels.jsonl',[directory/'predictions.jsonl'])
            write_json(directory/'metrics.json',metrics);results[domain]=metrics
    summary={'schema':'usersim_history_prior_comparison_v1','uniform':uniform,'history_empirical_laplace1':results,
             'fixed_alpha':1.0,'prediction_sealed_before_labels_opened':True,'original_test_rows':sum(counts.values()),
             'interpretation':'Balanced test cohorts change class priors. These scores do not estimate natural-population calibration.'}
    write_json(out/'metrics.json',summary)
    write_json(out/'COMPLETE',{'run_config_sha256':digest(out/'run_config.json'),'metrics_sha256':digest(out/'metrics.json'),'prediction_seal_sha256':digest(out/'PREDICTIONS_COMPLETE')})
    print(json.dumps({'status':'COMPLETE','rows':sum(counts.values()),'unsupported':dict(unsupported),'out':str(out)},ensure_ascii=False),flush=True)
    return summary

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,default=Path('/data3/lyq/usersim_baselines_20261022/runs/data'));ap.add_argument('--out',type=Path,default=Path('/data3/lyq/usersim_baselines_20261022/runs/history_priors'));a=ap.parse_args();run(a.data,a.out)
