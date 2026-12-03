"""Strict response-baseline tables and paired user-cluster bootstrap CIs.

The registry is explicit and fixed: no checkpoint is chosen using test scores.
Original predictions are rescored with metrics.py, preserving all query UIDs.
Correlations are always within one numeric task, never pooled across actions.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
import numpy as np
from metrics import score,validate_probability
from prepare_benchmark import digest,require,rows,write_json,jhash

SCHEMA='baseline_comparison_registry_v1'
DEFAULT_SEED=20261022

def weighted_pearson(x,y,w):
    w=np.asarray(w,dtype=float);total=float(w.sum())
    if total<=0:return None
    x,y=np.asarray(x,dtype=float),np.asarray(y,dtype=float)
    mx,my=float(np.dot(w,x)/total),float(np.dot(w,y)/total)
    vx,vy=float(np.dot(w,(x-mx)**2)),float(np.dot(w,(y-my)**2))
    if vx<1e-24 or vy<1e-24:return None
    return float(np.dot(w,(x-mx)*(y-my))/math.sqrt(vx*vy))

def weighted_statistics(task_arrays,weights):
    total=float(weights.sum());correct=0.;f1=[];corr={}
    for task,a in task_arrays.items():
        w=weights[a['indices']];y=a['y'];pred=a['prediction'];k=a['k']
        correct+=float(np.dot(w,pred==y))
        cm=np.bincount(y*k+pred,weights=w,minlength=k*k).reshape(k,k)
        den=cm.sum(0)+cm.sum(1)
        f1.append(float(np.divide(2*np.diag(cm),den,out=np.zeros(k),where=den>0).mean()))
        if a['numeric']:
            corr[task]=weighted_pearson(a['expected'],a['truth'],w)
    return {'accuracy':correct/total if total else None,'mean_task_macro_f1':float(np.mean(f1)),'expected_pearson':corr}

def cohort_arrays(inputs,labels,predictions):
    require(set(inputs)==set(labels)==set(predictions),'Missing or extra paired coverage')
    records=sorted(inputs.values(),key=lambda r:r['row_uid']);by_domain=defaultdict(list)
    for inp in records:by_domain[inp['domain']].append(inp)
    result={}
    for domain,rr in by_domain.items():
        uid_order=[r['row_uid'] for r in rr];user_names=sorted({str(r['user_id']) for r in rr});user_index={u:i for i,u in enumerate(user_names)}
        tasks=defaultdict(list)
        for i,r in enumerate(rr):tasks[r['task']].append((i,r))
        arrays={}
        for task,group in tasks.items():
            ids=[r['row_uid'] for _,r in group];first=group[0][1];k=len(first['options']);values=first.get('option_values');ordered=first.get('ordered',False)
            require(all((r['options'],r.get('option_values'),r.get('ordered',False))==(first['options'],values,ordered) for _,r in group),'Task semantics changed')
            p=np.asarray([predictions[u]['probabilities'] for u in ids],dtype=float);y=np.asarray([labels[u]['label_index'] for u in ids],dtype=int)
            require(p.shape==(len(ids),k),'Invalid paired probability array')
            numeric=bool(values and len(values)==k and all(type(v) in (int,float) for v in values) and (ordered or values==[0,1]))
            v=np.asarray(values,dtype=float) if numeric else None
            arrays[task]={'indices':np.asarray([i for i,_ in group],dtype=int),'y':y,'prediction':np.argmax(p,axis=1),'k':k,'numeric':numeric,
                          'expected':p@v if numeric else None,'truth':v[y] if numeric else None}
        result[domain]={'row_uids':uid_order,'user_indices':np.asarray([user_index[str(r['user_id'])] for r in rr],dtype=int),'n_users':len(user_names),'tasks':arrays}
    return result

def interval(point,samples):
    values=[float(x) for x in samples if x is not None and math.isfinite(x)]
    return {'delta_model_minus_reference':point,'ci95_percentile':[float(x) for x in np.quantile(values,[.025,.975])] if point is not None and len(values)>=max(1,int(.9*len(samples))) else None,
            'valid_resamples':len(values),'requested_resamples':len(samples)}

def paired_ci(model_cohort,reference_cohort, *, resamples=1000,seed=DEFAULT_SEED):
    require(set(model_cohort)==set(reference_cohort),'Paired domain coverage differs')
    result={}
    for domain,a in sorted(model_cohort.items()):
        b=reference_cohort[domain];require(a['row_uids']==b['row_uids'] and np.array_equal(a['user_indices'],b['user_indices']),'Paired UID/user alignment differs')
        require(set(a['tasks'])==set(b['tasks']),'Paired task coverage differs')
        for task,x in a['tasks'].items():
            z=b['tasks'][task];require(np.array_equal(x['y'],z['y']) and x['k']==z['k'] and x['numeric']==z['numeric'],'Paired labels/semantics differ')
        ones=np.ones(len(a['row_uids']));point_a=weighted_statistics(a['tasks'],ones);point_b=weighted_statistics(b['tasks'],ones)
        acc=[];f1=[];pearson={k:[] for k in point_a['expected_pearson']}
        domain_seed=(seed+int(hashlib.sha256(domain.encode()).hexdigest()[:8],16))%(2**32)
        rng=np.random.default_rng(domain_seed);n_users=a['n_users']
        for _ in range(resamples):
            multiplicity=rng.multinomial(n_users,np.full(n_users,1/n_users));w=multiplicity[a['user_indices']]
            aa,bb=weighted_statistics(a['tasks'],w),weighted_statistics(b['tasks'],w)
            acc.append(aa['accuracy']-bb['accuracy']);f1.append(aa['mean_task_macro_f1']-bb['mean_task_macro_f1'])
            for task in pearson:
                x,y=aa['expected_pearson'][task],bb['expected_pearson'][task];pearson[task].append(None if x is None or y is None else x-y)
        corr={}
        for task,samples in pearson.items():
            x,y=point_a['expected_pearson'][task],point_b['expected_pearson'][task];corr[task]=interval(None if x is None or y is None else x-y,samples)
        result[domain]={'n_questions':len(a['row_uids']),'n_users':n_users,'accuracy':interval(point_a['accuracy']-point_b['accuracy'],acc),
                       'mean_task_macro_f1':interval(point_a['mean_task_macro_f1']-point_b['mean_task_macro_f1'],f1),'expected_pearson_by_task':corr}
    return {'protocol':'paired nonparametric user-cluster bootstrap; each domain resamples whole users with replacement and keeps all their action questions; delta=model-reference',
            'resamples':resamples,'seed':seed,'interval':'95% percentile; null when constant correlation or <90% finite bootstrap replicates','domains':result}

def verify_seals(paths,evidence):
    require(bool(paths),'Registry entry has no completion seals')
    queue=list(paths);visited=set()
    while queue:
        spec=queue.pop(0);p=Path(spec['path'] if isinstance(spec,dict) else spec).resolve()
        if str(p) in visited:continue
        visited.add(str(p));require(p.is_file(),'Missing completion seal: '+str(p));sha=digest(p)
        if isinstance(spec,dict) and spec.get('sha256'):require(spec['sha256']==sha,'Changed registered completion seal')
        obj=json.loads(p.read_text())
        if 'status' in obj:require(str(obj['status']).lower() in ('pass','success','complete','completed','ready'),'Failed source completion')
        for field in ('files_sha256','files'):
            if isinstance(obj.get(field),dict):
                for name,info in obj[field].items():
                    expected=info if isinstance(info,str) else info.get('sha256') if isinstance(info,dict) else None
                    if isinstance(expected,str) and len(expected)==64:
                        path=Path(info['path']) if isinstance(info,dict) and info.get('path') else p.parent/name
                        path=path.resolve();require(path.is_file() and digest(path)==expected,'Completion payload missing/changed: '+str(path));evidence[str(path)]=expected
        scalar={'manifest_sha256':'manifest.json','run_config_sha256':'run_config.json','metrics_sha256':'metrics.json',
                'prediction_seal_sha256':'PREDICTIONS_COMPLETE','predictions_sha256':'predictions.jsonl','prediction_sha256':'predictions.jsonl'}
        if 'output_sha256' in obj:
            require(p.name.endswith('.COMPLETE.json'),'Unknown output seal filename')
            scalar['output_sha256']=p.name[:-len('.COMPLETE.json')]
        for field,name in scalar.items():
            if field not in obj:continue
            path=(p.parent/name).resolve();require(path.is_file() and digest(path)==obj[field],'Completion scalar payload missing/changed: '+str(path));evidence[str(path)]=obj[field]
            if name=='PREDICTIONS_COMPLETE':queue.append({'path':str(path),'sha256':obj[field]})
        evidence[str(p)]=sha

def compact_inputs(path,out):
    path=Path(path).resolve();out=Path(out);out.mkdir(parents=True,exist_ok=True);destination=out/(hashlib.sha256(str(path).encode()).hexdigest()[:16]+'.inputs.jsonl')
    fields=['row_uid','id','domain','dataset','task','user_id','options','option_values','ordered'];result={}
    with destination.open('w') as f:
        for row in rows(path):
            require(not {'label','label_index','answer_index','gold_rating','_provenance'}.intersection(row),'Input embeds heldout GT')
            small={k:row[k] for k in fields if k in row};small['id']=small['row_uid'];small['dataset']=small['domain'];require(small['row_uid'] not in result,'Repeated cohort UID');result[small['row_uid']]=small
            f.write(json.dumps(small,ensure_ascii=False,separators=(',',':'))+'\n')
    return destination,result

def load_labels(path):
    result={}
    for row in rows(path):
        uid=row['row_uid'];require(uid not in result,'Repeated sidecar UID');y=row.get('label_index',row.get('answer_index'));require(type(y) is int,'Invalid score-only label')
        result[uid]={'label_index':y}
    return result

def load_predictions(paths,inputs):
    result={}
    for path in paths:
        for row in rows(path):
            uid=row['row_uid'];require(uid in inputs and uid not in result,'Repeated/extra prediction UID')
            p,pred,_=validate_probability(row,len(inputs[uid]['options']));result[uid]={'probabilities':p,'prediction_index':pred}
    require(set(result)==set(inputs),'Missing prediction rows')
    return result

def f(value):return 'NA' if value is None else f'{value:.4f}'

def report_markdown(result):
    lines=['# User simulator baseline comparison','',
       'Primary task: predict user feedback conditioned on visible history and a candidate. Source-domain test and seven out-of-domain cohorts are reported separately. All entries are explicitly registered; checkpoints are not selected by test scores.','',
       'Probability scores use the fixed supplied sampling distribution. Balanced OOD cohorts do not measure natural-population calibration. Correlations use probability-weighted expected outcomes within one task.','']
    for scope in ('source_test','ood7'):
        lines+=['## '+scope,'','| Model | Dataset | N | Accuracy | Mean-task Macro-F1 | NLL | Brier |','|---|---|---:|---:|---:|---:|---:|']
        for key,entry in result['entries'].items():
            if entry['scope']!=scope:continue
            for domain,m in entry['metrics']['domains'].items():lines.append(f"| {entry['label']} | {domain} | {m['n_questions']} | {f(m['accuracy'])} | {f(m['task_mean_macro_f1'])} | {f(m['nll'])} | {f(m['brier_multiclass_sum'])} |")
        lines+=['','| Model | Task | Accuracy | Macro-F1 | NLL | Top-label ECE | AUROC | AP |','|---|---|---:|---:|---:|---:|---:|---:|']
        for entry in result['entries'].values():
            if entry['scope']!=scope:continue
            for task,m in entry['metrics']['tasks'].items():
                lines.append(f"| {entry['label']} | {task} | {f(m['accuracy'])} | {f(m['macro_f1'])} | {f(m['nll'])} | {f(m['top_label_ece_15bins'])} | {f(m.get('auroc_positive_index_1'))} | {f(m.get('average_precision_positive_index_1'))} |")
        lines+=['','| Model | Numeric task | Expected Pearson | Expected Spearman | Expected MAE | Expected RMSE | RPS |','|---|---|---:|---:|---:|---:|---:|']
        for entry in result['entries'].values():
            if entry['scope']!=scope:continue
            for task,m in entry['metrics']['tasks'].items():
                if 'expected_pearson' in m:lines.append(f"| {entry['label']} | {task} | {f(m['expected_pearson'])} | {f(m.get('expected_spearman'))} | {f(m.get('expected_mae'))} | {f(m.get('expected_rmse'))} | {f(m.get('rps_normalized'))} |")
        lines+=['']
    lines+=['## Paired uncertainty','','Differences below are model minus its registered reference. Whole-user bootstrap preserves dependence between multiple actions/exposures from the same user.','',
            '| Model vs reference | Dataset | Accuracy delta [95% CI] | Macro-F1 delta [95% CI] |','|---|---|---|---|']
    def ci(x):return f(x['delta_model_minus_reference'])+(' ['+', '.join(f(v) for v in x['ci95_percentile'])+']' if x['ci95_percentile'] is not None else ' [NA]')
    for key,comparison in result['paired_comparisons'].items():
        for domain,m in comparison['domains'].items():lines.append(f"| {key} | {domain} | {ci(m['accuracy'])} | {ci(m['mean_task_macro_f1'])} |")
    lines+=['','| Model vs reference | Numeric task | Expected Pearson delta [95% CI] |','|---|---|---|']
    for key,comparison in result['paired_comparisons'].items():
        for domain,m in comparison['domains'].items():
            for task,c in m['expected_pearson_by_task'].items():lines.append(f'| {key} | {domain}__{task} | {ci(c)} |')
    lines+=['','## Exposure and limits','']
    for key,e in result['entries'].items():lines.append(f"- {e['label']}: {e.get('exposure','not specified')}")
    lines+=['','Unavailable models or unsupported tasks must remain explicitly unavailable; they are not replaced with uniform probabilities. Full per-action metrics, calibration curves and provenance are retained in comparison.json.','']
    return '\n'.join(lines)

def run(registry_path,out, *, resamples=1000,seed=DEFAULT_SEED):
    registry_path=Path(registry_path).resolve();out=Path(out).resolve();registry=json.loads(registry_path.read_text());require(registry.get('schema')==SCHEMA,'Unknown comparison registry')
    entries=registry['entries'];require(entries and len({e['key'] for e in entries})==len(entries),'Duplicate/empty registry')
    require(all(re.fullmatch(r'[A-Za-z0-9_.-]+',e['key']) and e['scope'] in ('source_test','ood7') for e in entries),'Unsafe key/unknown scope')
    registry_sha=digest(registry_path)
    if (out/'COMPLETE').exists():
        seal=json.loads((out/'COMPLETE').read_text());require(seal['registry_sha256']==registry_sha and seal['resamples']==resamples and seal['seed']==seed,'Different completed comparison recipe')
        for name,sha in seal['files_sha256'].items():require(digest(out/name)==sha,'Completed comparison changed')
        completed=json.loads((out/'comparison.json').read_text())
        for p,sha in {**completed['evidence_sha256'],**completed['source_sha256']}.items():require(Path(p).is_file() and digest(p)==sha,'Completed comparison source changed: '+p)
        return completed
    out.mkdir(parents=True,exist_ok=True);evidence={str(registry_path):registry_sha};cohorts={};result={'schema':'usersim_baseline_comparison_v1','status':'PASS','registry_sha256':registry_sha,'entries':{},'paired_comparisons':{},'seed':seed,'resamples':resamples}
    for e in entries:
        verify_seals(e['seal_paths'],evidence)
        ip,lp=Path(e['input_path']).resolve(),Path(e['label_path']).resolve();key=(str(ip),str(lp))
        if key not in cohorts:
            compact,inputs=compact_inputs(ip,out/'cohorts');cohorts[key]=(compact,inputs,load_labels(lp));evidence[str(ip)]=digest(ip);evidence[str(lp)]=digest(lp)
        compact,inputs,labels=cohorts[key];pred_paths=[Path(p).resolve() for p in e['prediction_paths']]
        for p in pred_paths:
            require(str(p) in evidence,'Prediction is not bound by a verified completion seal: '+str(p));require(digest(p)==evidence[str(p)],'Prediction changed after completion validation')
        original_metric=Path(e['metrics_path']).resolve()
        if original_metric.exists():evidence[str(original_metric)]=digest(original_metric)
        m=score(compact,lp,pred_paths);write_json(out/'recomputed'/(e['key']+'.metrics.json'),m)
        predictions=load_predictions(pred_paths,inputs);arrays=cohort_arrays(inputs,labels,predictions)
        result['entries'][e['key']]={'label':e.get('label',e['key']),'scope':e['scope'],'exposure':e.get('exposure'),'metrics':m,'original_inputs_sha256':evidence[str(ip)]}
        e['_arrays']=arrays;e['_inputs']=inputs;e['_labels']=labels
    indexed={e['key']:e for e in entries}
    for e in entries:
        ref=e.get('reference_key')
        if not ref:continue
        require(ref in indexed and e['scope']==indexed[ref]['scope'],'Missing or mismatched comparison reference')
        b=indexed[ref];require(e['_inputs']==b['_inputs'] and e['_labels']==b['_labels'],'Paired comparison must have exactly identical UID/task/GT cohorts')
        result['paired_comparisons'][e['key']+' minus '+ref]=paired_ci(e['_arrays'],b['_arrays'],resamples=resamples,seed=seed)
    result['evidence_sha256']=evidence;result['source_sha256']={str(Path(__file__).resolve()):digest(__file__),str(Path(__file__).with_name('metrics.py').resolve()):digest(Path(__file__).with_name('metrics.py'))}
    write_json(out/'comparison.json',result);(out/'report.md').write_text(report_markdown(result))
    write_json(out/'COMPLETE',{'status':'PASS','registry_sha256':registry_sha,'resamples':resamples,'seed':seed,'files_sha256':{n:digest(out/n) for n in ('comparison.json','report.md')}})
    print(json.dumps({'status':'PASS','entries':len(entries),'paired':len(result['paired_comparisons']),'out':str(out)}),flush=True)
    return result

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--registry',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--resamples',type=int,default=1000);ap.add_argument('--seed',type=int,default=DEFAULT_SEED);a=ap.parse_args();run(a.registry,a.out,resamples=a.resamples,seed=a.seed)
