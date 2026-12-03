"""Independent CPU reconstruction of KuaiRand historical task counts, GT blind."""
from collections import Counter
import json
import math
from pathlib import Path
import re
from prepare_benchmark import ROOT,digest,rows,require,write_json

DATA=Path('/data3/lyq/usersim_baselines_20261022/runs/data')
OUT=DATA.parent/'history_priors_v2'

def audit():
    predictions={r['row_uid']:r for r in rows(OUT/'history_empirical_laplace1.predictions.jsonl')}
    tasks=Counter();examples={};disagree=0;total=0
    for inp in rows(DATA/'test/inputs.jsonl'):
        if inp['domain']!='kuairand':continue
        k=len(inp['options']);counts=[0]*k
        require(inp['option_values']==list(range(k)),'Unexpected option order')
        if k==2:require(inp['options']==['No','Yes'],'Yes index must be1')
        for line in inp['history_lines']:
            time,video,feedback,tab,is_random=json.loads(line)
            duration=float(re.search(r'duration_ms=(\d+(?:\.\d+)?)',video).group(1));play=float(feedback[7]);total+=1
            disagree+=int(int(feedback[6])!=int(play>=min(duration,18000)))
            task=inp['task']
            if task=='click_or_valid_play':value=int(feedback[0])
            elif task=='like':value=int(feedback[1])
            elif task=='long_view':value=int(feedback[6])
            elif task=='complete_view':value=int(play>=duration)
            elif task=='short_view':value=int(play<min(duration,3000))
            elif task=='watch_ratio':
                ratio=play/duration;value=0 if ratio==0 else 1+sum(ratio>=bound for bound in [.25,.5,.9,1.])
            else:raise AssertionError('Unknown historical action')
            counts[value]+=1
        expected=[(c+1)/(sum(counts)+k) for c in counts];pred=predictions[inp['row_uid']]
        require(pred['context_audit']['history_histogram']==counts and pred['context_audit']['history_used']==sum(counts),'Historical count mismatch')
        require(max(abs(p-q) for p,q in zip(pred['probabilities'],expected))<1e-15,'Historical probability mismatch')
        tasks[task]+=1
        if task not in examples:examples[task]={'row_uid':inp['row_uid'],'visible_history':sum(counts),'manual_counts':counts,'fixed_alpha':1,'manual_probability':expected,'prediction_probability':pred['probabilities'],'GT_not_opened':True}
    result={'status':'PASS','schema':'history_prior_semantics_audit_v1','questions_by_task':dict(tasks),'history_rows_with_query_repetitions':total,'released_long_view_vs_textual_formula_disagreements':disagree,'manual_reconstruction_examples':examples,
      'task_contract':'long_view uses released historical long_view flag exactly as original GT builder; complete/short/watch_ratio use each past item duration; click_or_valid_play copies released is_click, without treating it as pure click.',
      'alpha':1.0,'test_label_sidecar_opened':False,'source_pins':{str(ROOT/'scripts/prepare_usersim_kuai_ood.py'):digest(ROOT/'scripts/prepare_usersim_kuai_ood.py'),str(OUT/'history_empirical_laplace1.predictions.jsonl'):digest(OUT/'history_empirical_laplace1.predictions.jsonl')},'audit_source_sha256':digest(__file__)}
    write_json(DATA.parent/'audits/history_prior_semantics_v2.json',result);print(json.dumps({'status':'PASS','questions':sum(tasks.values()),'task_counts':dict(tasks),'history_rows_checked':total}))
    return result

if __name__=='__main__':audit()
