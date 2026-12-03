"""Seal exact-domain derivatives of fixed full-cohort predictions for paired CIs."""
from collections import defaultdict
import json
from pathlib import Path
from prepare_benchmark import digest,jhash,rows,require,write_json
from compare_baselines import verify_seals
from metrics import score

BASE=Path('/data3/lyq/usersim_baselines_20261022/runs')

def seal():
    history=BASE/'history_priors_v2';evidence={};verify_seals([str(history/'COMPLETE')],evidence)
    global_predictions={r['row_uid']:r for r in rows(history/'history_empirical_laplace1.predictions.jsonl')}
    source_inputs={};source_labels={};global_input_sha=digest(BASE/'data/test/inputs.jsonl')
    for r in rows(BASE/'data/test/inputs.jsonl'):
        source_inputs[r['row_uid']]={k:r[k] for k in ('row_uid','domain','task','user_id','options','option_values','ordered')}
    for r in rows(BASE/'data/test/labels.jsonl'):source_labels[r['row_uid']]=r
    by_domain=defaultdict(set)
    for uid,r in source_inputs.items():by_domain[r['domain']].add(uid)
    result={}
    for domain,uids in by_domain.items():
        if domain=='mind':continue
        directory=history/'scoring_cohorts'/domain;inputs=list(rows(directory/'inputs.jsonl'));labs=list(rows(directory/'labels.jsonl'));preds=list(rows(directory/'predictions.jsonl'))
        require({r['row_uid'] for r in inputs}=={r['row_uid'] for r in labs}=={r['row_uid'] for r in preds}==uids,'Incomplete derivative domain cohort')
        for r in inputs:require(r==source_inputs[r['row_uid']],'Derivative input semantics changed')
        for r in labs:require(r==source_labels[r['row_uid']],'Derivative label changed')
        for r in preds:require(r==global_predictions[r['row_uid']] and r['status']=='ok','Derivative prediction changed or unsupported')
        proof={'schema':'usersim_exact_domain_derivative_v1','status':'PASS','model':'history_empirical_laplace1','domain':domain,'rows':len(uids),
               'selection':'All and only original frozen test UIDs in this domain; independent of labels or predictions; no unsupported-row removal.',
               'parent_prediction_seal_sha256':digest(history/'PREDICTIONS_COMPLETE'),'global_inputs_sha256':global_input_sha,
               'UIDs_sha256':jhash(sorted(uids)),'source_sha256':digest(__file__),
               'files_sha256':{n:digest(directory/n) for n in ('inputs.jsonl','labels.jsonl','predictions.jsonl','metrics.json')}}
        write_json(directory/'DERIVATIVE_COMPLETE.json',proof);result['history_empirical_laplace1/'+domain]={'directory':str(directory),'seal_sha256':digest(directory/'DERIVATIVE_COMPLETE.json')}
    # Matching compact-cohort reference derivatives allow strict full UID paired
    # comparisons without dropping the unavailable MIND historical-CTR task.
    for model in ('sft4375','joint_rl4','decider_v8_zero'):
        parent=BASE/'reference_models'/model
        if not (parent/'COMPLETE').exists():continue
        ev={};verify_seals([str(parent/'COMPLETE')],ev);preds={r['row_uid']:r for r in rows(parent/'predictions.jsonl')}
        require(set(preds)==set(source_inputs),'Reference full cohort coverage differs')
        for domain,uids in by_domain.items():
            if domain=='mind':continue
            directory=parent/'scoring_cohorts'/domain;directory.mkdir(parents=True,exist_ok=True)
            paths=[directory/n for n in ('inputs.jsonl','labels.jsonl','predictions.jsonl')]
            if (directory/'DERIVATIVE_COMPLETE.json').exists():
                verify_seals([str(directory/'DERIVATIVE_COMPLETE.json')],{});continue
            with paths[0].open('w') as fi,paths[1].open('w') as fl,paths[2].open('w') as fp:
                for uid in sorted(uids):
                    for handle,value in ((fi,source_inputs[uid]),(fl,source_labels[uid]),(fp,preds[uid])):handle.write(json.dumps(value,ensure_ascii=False,separators=(',',':'))+'\n')
            metric=score(*paths[:2],[paths[2]]);write_json(directory/'metrics.json',metric)
            proof={'schema':'usersim_exact_domain_derivative_v1','status':'PASS','model':model,'domain':domain,'rows':len(uids),
                'selection':'All and only original frozen test domain UIDs; no GT/score filtering.',
                'parent_prediction_seal_sha256':digest(parent/'PREDICTIONS_COMPLETE'),'global_inputs_sha256':global_input_sha,
                'UIDs_sha256':jhash(sorted(uids)),'source_sha256':digest(__file__),
                'files_sha256':{n:digest(directory/n) for n in ('inputs.jsonl','labels.jsonl','predictions.jsonl','metrics.json')}}
            write_json(directory/'DERIVATIVE_COMPLETE.json',proof);result[model+'/'+domain]={'directory':str(directory),'seal_sha256':digest(directory/'DERIVATIVE_COMPLETE.json')}
    out=BASE/'audits/exact_domain_derivatives.json';write_json(out,{'status':'PASS','cohorts':result,'MIND':'history prior unsupported; no invented CTR probability or pooled substitute.'});print(json.dumps({'status':'PASS','cohorts':len(result),'audit':str(out)}),flush=True)
    return result

if __name__=='__main__':seal()
