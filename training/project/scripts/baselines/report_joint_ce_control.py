#!/usr/bin/env python3
"""Complete four-epoch matched CE/RL report, triggered by four sealed barriers.

No model is trained/inferred here. All epochs and all seven response domains
and twelve TIGER domain/rank/split cohorts are retained. Historical RL response
predictions are allowlist-converted and rescored on identical fixed sidecars;
embedded historical answers are never copied into new inference records.
"""
from __future__ import annotations
import argparse
import fcntl
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
BASE=Path('/data3/lyq/usersim_baselines_20261022')
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'src'),str(ROOT/'vendor/decider')]
import train_sidreasoner_joint_ce_control as trainer
import import_reference_predictions as legacy
import compare_baselines as comparison
from metrics import atomic_json,digest,require,score,read_jsonl
from append_external_report import append_report

SCHEMA='matched_joint_ce_four_epoch_report_v1'
N_OOD=31695
N_TIGER=62162
DOMAINS={'kuairand':4000,'kuairec':4800,'mind':4000,'tenrec':2400,
         'amazon_movies':3510,'amazon_books':2985,'google_local_2021_new_york':10000}
TIGER_COUNTS={'amazon_industrial':{'validation':4532,'test':4533},'amazon_games':{'validation':6142,'test':6142},'amazon_office':{'validation':4866,'test':4866}}
ANCHOR='joint-ce-same-kl-matched-four-epoch-20261022'
SOURCES=('scripts/baselines/report_joint_ce_control.py','scripts/baselines/import_reference_predictions.py',
 'scripts/baselines/metrics.py','scripts/baselines/compare_baselines.py','scripts/baselines/prepare_benchmark.py',
 'scripts/baselines/append_external_report.py','scripts/append_mixed_experiment_report.py')


def read(path):return json.loads(Path(path).read_text())
def source_identity():return {str(ROOT/p):digest(ROOT/p) for p in (*SOURCES,*trainer.source_identity())}
def stable(path,payload):
    path=Path(path)
    if path.exists():require(read(path)==payload,'Changed sealed CE report artifact: '+str(path))
    else:atomic_json(path,payload)

def pins(directory,seal,evidence):
    directory=Path(directory).resolve()
    for name,want in seal.get('files_sha256',{}).items():
        p=(directory/name).resolve();require(p.is_relative_to(directory) and digest(p)==want,'Changed epoch barrier payload')
        evidence[str(p)]=want
    for name,want in seal.get('evidence_sha256',{}).items():
        p=Path(name).resolve();require(digest(p)==want,'Changed epoch barrier evidence');evidence[str(p)]=want


def load_barriers(ce_root):
    ce_root=Path(ce_root).resolve();indices={};evidence={};plan_identity=None
    expected={(d,v,s) for d in TIGER_COUNTS for v in ('A','C') for s in ('validation','test')}
    for epoch in range(1,5):
        path=ce_root/f'epoch_evaluations/epoch{epoch}';seal=read(path/'COMPLETE.json');index=read(path/'metrics_index.json')
        require(seal['status']=='PASS' and seal['epoch']==epoch and seal['files_sha256']['metrics_index.json']==digest(path/'metrics_index.json'),
                'Missing/changed completed epoch barrier')
        pins(path,seal,evidence);evidence[str(path/'COMPLETE.json')]=digest(path/'COMPLETE.json')
        require(index['schema']=='matched_ce_epoch_evaluation_index_v1' and index['status']=='PASS' and index['epoch']==epoch,
                'Wrong CE epoch evaluation index')
        identity=(index['plan']['path'],index['plan']['sha256'])
        require(digest(identity[0])==identity[1] and (plan_identity is None or plan_identity==identity),'CE epochs use different campaign plans')
        plan_identity=identity;evidence[identity[0]]=identity[1]
        for name,want in index['source_sha256'].items():require(digest(name)==want,'Changed CE evaluator/source');evidence[name]=want
        cp=index['checkpoint'];proof=trainer.verify_ce_adapter(cp['path'],epoch=epoch,require_production=True)
        require(cp['complete_sha256']==proof['checkpoint_sha256'] and cp['adapter_sha256']==proof['adapter_sha256'] and
                cp['progress']==proof['progress'] and proof['progress']['update']==epoch*2590 and
                proof['progress']['questions_seen']==epoch*124316,'Epoch evaluation references a different checkpoint')
        evidence[str(Path(cp['path'])/'COMPLETE')]=cp['complete_sha256']
        for name,want in proof['files_sha256'].items():evidence[str(Path(cp['path'])/name)]=want
        seen=set()
        for entry in index['tiger']:
            key=(entry['domain'],entry['variant'],entry['split']);require(key in expected and key not in seen,'Duplicate/wrong TIGER cohort')
            require(entry['n_questions']==TIGER_COUNTS[key[0]][key[2]],'TIGER cohort denominator changed');seen.add(key)
            for kind in ('metrics','complete'):
                spec=entry[kind];require(digest(spec['path'])==spec['sha256'],'Changed TIGER result');evidence[spec['path']]=spec['sha256']
        require(seen==expected and sum(e['n_questions'] for e in index['tiger'])==N_TIGER,'CE epoch omits a required TIGER cohort')
        spec=index['ood']['metrics'];require(spec['n_questions']==N_OOD and digest(spec['path'])==spec['sha256'],'Changed seven-domain OOD result')
        evidence[spec['path']]=spec['sha256'];indices[epoch]=index
    return indices,evidence


def verify_metric(metric,ready):
    require(metric['schema']=='usersim_baseline_metrics_v1' and metric['status']=='PASS' and metric['n_questions']==N_OOD and
            {d:v['n_questions'] for d,v in metric['domains'].items()}==DOMAINS,'Response metric cohort changed')
    require(metric['sources_sha256']['inputs']==ready['inputs']['sha256'] and metric['sources_sha256']['labels']==ready['labels']['sha256'],
            'Response scores use different shared input/GT bytes')


def common_inputs(base):
    directory=Path(base)/'runs/data/test';ready=read(directory/'READY.json')
    require(ready['rows']==N_OOD and ready['domains']==DOMAINS and digest(directory/'inputs.jsonl')==ready['inputs']['sha256'],
            'Fixed seven-domain inputs changed')
    inputs={}
    fields=('row_uid','domain','task','user_id','options','option_values','ordered','metadata_sanitized')
    for row in read_jsonl(directory/'inputs.jsonl'):
        uid=row['row_uid'];require(uid not in inputs,'Duplicate response UID');inputs[uid]={k:row[k] for k in fields}
    require(len(inputs)==N_OOD,'Response input denominator changed')
    return directory,ready,inputs


def convert_rl_reference(epoch,out,base,data,ready,inputs):
    """Keep fixed old logits/probabilities, seal conversion before score-sidecar use."""
    directory=Path(out)/'reference_metrics'/f'joint_rl_epoch{epoch}';directory.mkdir(parents=True,exist_ok=True)
    src=ROOT/f'runs/sidreasoner_joint_rl4_20261021_v2/ood/epoch{epoch}'
    cp=ROOT/f'runs/sidreasoner_joint_rl4_20261021_v2/train/checkpoints/step_{epoch*2590:08d}'
    require(digest(cp/'run_config.json')==trainer.MATCHED_RL_CONFIG_SHA256,'Historical RL is not the matched recipe')
    evidence={str(cp/'run_config.json'):digest(cp/'run_config.json')};stages={}
    for kind in ('rating','usersim'):
        path=src/kind;seal=read(path/'COMPLETE');require(seal['status']=='PASS','Historical RL OOD inference unavailable')
        for name,want in seal['files_sha256'].items():require(digest(path/name)==want,'Changed historical OOD payload');evidence[str(path/name)]=want
        evidence[str(path/'COMPLETE')]=digest(path/'COMPLETE');cfg=read(path/'run_config.json');progress=cfg['adapter']['progress']
        require(cfg['epoch']==epoch and progress['epoch']==epoch and progress['update']==epoch*2590 and progress['epoch_endpoint'] is True and
                Path(cfg['adapter']['path']).resolve()==cp.resolve() and cfg['temperature']==1.,'Historical RL OOD uses another endpoint or temperature')
        cache_manifest=Path(cfg['cache'])/'manifest.json'
        require(digest(cache_manifest)==cfg['cache_manifest_sha256'],'Historical OOD context cache changed')
        evidence[str(cache_manifest)]=cfg['cache_manifest_sha256']
        for name,want in cfg['adapter']['files_sha256'].items():
            path_cp=cp/name;require(digest(path_cp)==want,'Historical RL adapter payload changed');evidence[str(path_cp)]=want
        stages[kind]={'path':str(path),'n_questions':cfg['n_questions']}
    recipe={'epoch':epoch,'evidence_sha256':evidence,'inputs_sha256':ready['inputs']['sha256'],
            'source_sha256':digest(legacy.__file__),'conversion':'frozen allowlist; preservep; ignorelegacyembeddedGT; derivefiniteT1logpfromverifiedlogits'}
    if (directory/'COMPLETE.json').exists():
        marker=read(directory/'COMPLETE.json');require(marker['recipe']==recipe,'Changed fixed reference recipe')
        for name,want in marker['files_sha256'].items():require(digest(directory/name)==want,'Changed converted reference metric')
        metric=read(directory/'metrics.json');verify_metric(metric,ready)
        return metric,{**evidence,str(directory/'COMPLETE.json'):digest(directory/'COMPLETE.json'),
                       **{str(directory/name):want for name,want in marker['files_sha256'].items()}}
    pred=directory/'predictions.jsonl';temporary=pred.with_name(pred.name+'.tmp');seen=set()
    with temporary.open('w') as f:
        for kind,spec in stages.items():
            count=0
            for old in read_jsonl(Path(spec['path'])/'predictions.jsonl'):
                uid=old['id'];require(uid in inputs and uid not in seen,'Historical reference changed UID coverage')
                row=legacy.convert_record(old,inputs[uid],f'joint_rl_epoch{epoch}');f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n');seen.add(uid);count+=1
            require(count==spec['n_questions'],'Historical inference count changed')
    require(seen==set(inputs),'Historical reference omits shared OOD queries');temporary.replace(pred)
    stable(directory/'PREDICTIONS_COMPLETE.json',{'status':'PASS','n_questions':N_OOD,'predictions_sha256':digest(pred),'recipe':recipe,
                                                'new_score_labels_read':False})
    metric=score(data/'inputs.jsonl',data/'labels.jsonl',[pred]);verify_metric(metric,ready);atomic_json(directory/'metrics.json',metric)
    marker={'status':'PASS','recipe':recipe,'files_sha256':{name:digest(directory/name) for name in ('predictions.jsonl','PREDICTIONS_COMPLETE.json','metrics.json')}}
    stable(directory/'COMPLETE.json',marker)
    return metric,{**evidence,str(directory/'COMPLETE.json'):digest(directory/'COMPLETE.json'),
                   **{str(directory/name):want for name,want in marker['files_sha256'].items()}}


def sft_reference(base,data,ready,out):
    folder=Path(base)/'runs/reference_models/sft4375';evidence={}
    comparison.verify_seals([str(folder/'COMPLETE')],evidence)
    pred=folder/'predictions.jsonl';require(str(pred.resolve()) in evidence,'SFT predictions unsealed')
    metric=score(data/'inputs.jsonl',data/'labels.jsonl',[pred]);verify_metric(metric,ready)
    target=Path(out)/'reference_metrics/sft4375_metrics.json';stable(target,metric);evidence[str(target)]=digest(target)
    return metric,evidence


def load_ce_response(index,ready):
    metric=read(index['ood']['metrics']['path']);verify_metric(metric,ready)
    evidence={};epoch=index['epoch'];cp=index['checkpoint']
    expected={str(Path(index['ood']['evaluation_root'])/f'shard{i}/predictions.jsonl') for i in range(4)}
    require(set(metric['sources_sha256']['predictions'])==expected,'CE response model has different shard paths')
    for name,want in metric['sources_sha256']['predictions'].items():
        pred=Path(name);require(digest(pred)==want,'Changed CE response predictions');evidence[str(pred)]=want
        folder=pred.parent;seal=read(folder/'COMPLETE');require(seal['status']=='PASS','CE inference incomplete');pins(folder,seal,evidence)
        cfg=read(folder/'run_config.json');require(cfg['policy']==f'matched_ce_same_kl_epoch{epoch}' and
            cfg['adapter']['path']==cp['path'] and cfg['adapter']['files_sha256']['adapter_model.safetensors']==cp['adapter_sha256'],
            'CE response inference used a different checkpoint')
        evidence[str(folder/'COMPLETE')]=digest(folder/'COMPLETE')
    return metric,evidence


def tiger_results(index):
    results=[];unavailable={};evidence={};epoch=index['epoch'];ce_key=f'matched_ce_epoch{epoch}';rl_key=f'joint_rl_epoch{epoch}'
    for entry in index['tiger']:
        metric=read(entry['metrics']['path']);seal=read(entry['complete']['path'])
        require(seal['status']=='PASS' and seal['metrics_sha256']==digest(entry['metrics']['path']),'TIGER score seal changed')
        for name,want in seal['evidence_sha256'].items():require(digest(name)==want,'Changed TIGER evidence');evidence[name]=want
        require(metric['status']=='PASS' and metric['schema']=='matched_ce_same_kl_tiger_comparison_v1' and metric['epoch']==epoch and
                all(metric[k]==entry[k] for k in ('domain','variant','split','n_questions')) and metric['pool_recall_invariant'] is True,
                'Wrong TIGER result epoch/cohort')
        models=metric['models'];require('tiger' in models and ce_key in models,'Missing CE/TIGER ranking results')
        require(all(not name.startswith('joint_rl_epoch') or name==rl_key for name in models),'Another RL epoch was compared')
        for name,values in models.items():require(abs(values['recall_at_10']-models['tiger']['recall_at_10'])<1e-12,'NaturalpoolR10 changed')
        for name in ('sft4375',rl_key):
            if name not in models:unavailable[f"epoch{epoch}/{entry['domain']}/{entry['variant']}/{entry['split']}/{name}"]=metric.get('unavailable_references',{}).get(name,'not present')
        results.append(metric)
    return results,unavailable,evidence


def paired_response(ce,rl,sft,inputs,data):
    # Scoring-only boundary. Whole-user resampling occurs separately in each
    # domain, so identical reindexed user IDs in other domains never collide.
    labels=comparison.load_labels(data/'labels.jsonl');cohorts={}
    for name,metric in (('ce',ce),('rl',rl),('sft',sft)):
        predictions=comparison.load_predictions(list(metric['sources_sha256']['predictions']),inputs)
        cohorts[name]=comparison.cohort_arrays(inputs,labels,predictions)
    return {name:comparison.paired_ci(cohorts['ce'],cohorts[ref],resamples=1000,seed=20261022)
            for name,ref in (('ce_minus_same_epoch_rl','rl'),('ce_minus_sft4375','sft'))}


def f(value):return 'NA' if value is None else f'{value:.4f}'
def numeric_unit(task):return 'rating points' if task=='rating' else 'ordinal bin index' if task in ('watch_time','watch_ratio') else 'binary/declared values'


def render(result):
    lines=['# Matched joint CE+same-KL versus soft-target training: all four epochs','',
      f"Status: **{result['status']}**. Every fixed epoch 1–4 is shown. No OOD/test score chooses a checkpoint, prompt or variant.",'',
      'The control and RL share SFT4375 initialization and frozen reference, all 124,316 author training rows per epoch, ABC3+C1 prompts and permutations, natural/injected weights 1/0.1, four ranks, global batch 48, 10,360 updates, LoRA rank 16/alpha 32, Adam and its schedule, and KL weight 0.001. The historical jointRL model uses detached KL-tilted soft-target cross-entropy plus 0.001 forward KL; it does not use sampled GRPO or the earlier 0.8 expected-reward/0.2 CE objective. The matched control replaces only its target by GT one-hot, keeping the same 0.001 forward KL.',
      '', 'Here RL is the historical model name for that soft-target construction. This comparison controls additional Amazon data and training budget. It estimates the effect of that target/objective construction under this fixed recipe; it does not establish that all RL algorithms generalize. Historical tests have been inspected during method development.',
      '', 'Response calibration is measured on the fixed artificial balanced cohort. NLL/Brier/RPS assess overall probability fidelity; expected-value MAE is not itself a proper distributional rule. Ratings use actual values, while watch-time/watch-ratio expectations use bin indices, not seconds/physical ratios.',
      '', '| Epoch | Domain | N | SFT Acc/F1 | RL Acc/F1 | CE Acc/F1 | CE−RL Acc/F1 | CE NLL/Brier | RL NLL/Brier |',
      '|---:|---|---:|---|---|---|---|---|---|']
    sft=result['sft']
    for epoch in range(1,5):
        pack=result['epochs'][str(epoch)];ce,rl=pack['ce_ood'],pack['rl_ood']
        for domain in sorted(DOMAINS):
            a,b,s=ce['domains'][domain],rl['domains'][domain],sft['domains'][domain]
            lines.append(f"| {epoch} | {domain} | {a['n_questions']} | {f(s['accuracy'])}/{f(s['task_mean_macro_f1'])} | {f(b['accuracy'])}/{f(b['task_mean_macro_f1'])} | {f(a['accuracy'])}/{f(a['task_mean_macro_f1'])} | {f(a['accuracy']-b['accuracy'])}/{f(a['task_mean_macro_f1']-b['task_mean_macro_f1'])} | {f(a['nll'])}/{f(a['brier_multiclass_sum'])} | {f(b['nll'])}/{f(b['brier_multiclass_sum'])} |")
    lines += ['', '| Epoch | Domain | CE−RL Acc [95%CI] | CE−RL task-mean F1 [95%CI] | CE−SFT Acc [95%CI] | CE−SFT task-mean F1 [95%CI] |',
              '|---:|---|---|---|---|---|']
    def interval_text(value):
        point=value['delta_model_minus_reference'];ci=value['ci95_percentile']
        return f'{point:+.4f} ['+', '.join(f'{x:+.4f}' for x in ci)+']' if point is not None and ci else 'NA'
    for epoch in range(1,5):
        pair=result['epochs'][str(epoch)]['paired_ood']
        for domain in sorted(DOMAINS):
            cells=[]
            for name in ('ce_minus_same_epoch_rl','ce_minus_sft4375'):
                cells += [interval_text(pair[name]['domains'][domain][metric]) for metric in ('accuracy','mean_task_macro_f1')]
            lines.append('| '+' | '.join([str(epoch),domain,*cells])+' |')
    lines += ['', 'Response uncertainty uses paired whole-user resampling separately within each domain (1,000 fixed-seed replicates); F1 is task-equal Macro-F1. The JSON also retains within-task expected-Pearson contrast intervals. These are pointwise percentile intervals without multiple-testing correction. No cross-domain user-ID pooling is performed.', '']
    lines += ['', '| Epoch | Action/rating task | N | SFT Acc/F1 | RL Acc/F1 | CE Acc/F1 | CE Pearson/Spearman | RL Pearson/Spearman | Scale |',
              '|---:|---|---:|---|---|---|---|---|---|']
    for epoch in range(1,5):
        pack=result['epochs'][str(epoch)]
        for task,a in sorted(pack['ce_ood']['tasks'].items()):
            b,s=pack['rl_ood']['tasks'][task],sft['tasks'][task]
            lines.append(f"| {epoch} | {task} | {a['n_questions']} | {f(s['accuracy'])}/{f(s['macro_f1'])} | {f(b['accuracy'])}/{f(b['macro_f1'])} | {f(a['accuracy'])}/{f(a['macro_f1'])} | {f(a.get('expected_pearson'))}/{f(a.get('expected_spearman'))} | {f(b.get('expected_pearson'))}/{f(b.get('expected_spearman'))} | {numeric_unit(a['task'])} |")
    lines += ['', '| Epoch | Domain | Rank variant | Split | N | TIGER R5/N5/N10 | SFT R5/N5/N10 | RL(same epoch) R5/N5/N10 | CE R5/N5/N10 | CE−RL N10 [95%CI] |',
              '|---:|---|---|---|---:|---|---|---|---|---|']
    for epoch in range(1,5):
        for metric in sorted(result['epochs'][str(epoch)]['tiger'],key=lambda x:(x['domain'],x['variant'],x['split'])):
            models=metric['models'];cekey=f'matched_ce_epoch{epoch}';rlkey=f'joint_rl_epoch{epoch}'
            values=['/'.join(f(models.get(name,{}).get(k)) for k in ('recall_at_5','ndcg_at_5','ndcg_at_10')) for name in ('tiger','sft4375',rlkey,cekey)]
            contrast=metric.get('matched_contrasts',{}).get('ce_minus_'+rlkey)
            ci='NA'
            if contrast:
                point=contrast['point']['ndcg_at_10'];interval=contrast['bootstrap95']['intervals']['ndcg_at_10'];ci=f"{point:+.4f} [{interval['low']:+.4f}, {interval['high']:+.4f}]"
            lines.append('| '+' | '.join([str(epoch),metric['domain'],metric['variant'],metric['split'],str(metric['n_questions']),*values,ci])+' |')
    lines += ['', 'TIGER metrics use the complete author SID-group natural Top10 pool, preserving all aliases, unrecalled GT and full query denominators. R@10 is invariant under reranking. A supplies ranks; C renders none. Ranking confidence intervals are paired whole-user 95% percentile intervals, pointwise with no multiple-testing correction; no automatic significance label is assigned.',
              '', 'Full per-class F1, confusion matrices, probability metrics and all R@1/R@5/R@10/N@5/N@10/MRR@10 values are retained in comparison.json and the sealed original metrics. Missing reference artifacts are explicit, never imputed.',
              '', '[Complete comparison and source hashes](comparison.json)','']
    if result['unavailable_references']:lines += ['## Unavailable references','',json.dumps(result['unavailable_references'],ensure_ascii=False,indent=2),'']
    return '\n'.join(lines)


def build(base=BASE,ce_root=None,out=None,append=False):
    base=Path(base).resolve();ce_root=Path(ce_root or base/'runs/joint_ce_control').resolve();out=Path(out or ce_root/'report').resolve()
    require(out.is_relative_to(base) and ce_root.is_relative_to(base),'CE report outputs must be on data3')
    recipe={'schema':SCHEMA,'ce_root':str(ce_root),'source_sha256':source_identity(),'epochs':[1,2,3,4],
            'protocol_sha256':digest(ce_root/'protocol.json'),'append_anchor':ANCHOR,'append_requested':bool(append),
            'ood_bootstrap':{'resamples':1000,'seed':20261022,'unit':'whole user within each domain','multiple_testing_correction':False}}
    if (out/'COMPLETE.json').exists():
        seal=read(out/'COMPLETE.json');require(seal['recipe']==recipe,'Changed completed CE report recipe')
        for name,want in seal['files_sha256'].items():require(digest(out/name)==want,'Changed completed CE report')
        for name,want in seal['evidence_sha256'].items():require(digest(name)==want,'Changed CE report evidence')
        return seal
    indices,evidence=load_barriers(ce_root);evidence[str(ce_root/'protocol.json')]=recipe['protocol_sha256'];out.mkdir(parents=True,exist_ok=True);stable(out/'report_recipe.json',recipe)
    data,ready,inputs=common_inputs(base);evidence[str(data/'READY.json')]=digest(data/'READY.json')
    sft,ev=sft_reference(base,data,ready,out);evidence.update(ev)
    result={'schema':SCHEMA,'status':'PASS','recipe':recipe,'sft':sft,'epochs':{},'unavailable_references':{},'no_test_selection':True}
    for epoch,index in indices.items():
        ce,ev=load_ce_response(index,ready);evidence.update(ev)
        rl,ev=convert_rl_reference(epoch,out,base,data,ready,inputs);evidence.update(ev)
        require(set(ce['tasks'])==set(rl['tasks'])==set(sft['tasks']),'CE/RL/SFT task coverage differs')
        tr,na,ev=tiger_results(index);evidence.update(ev);result['unavailable_references'].update(na)
        result['epochs'][str(epoch)]={'checkpoint':index['checkpoint'],'ce_ood':ce,'rl_ood':rl,'tiger':tr,'paired_ood':paired_response(ce,rl,sft,inputs,data)}
    if result['unavailable_references']:result['status']='PARTIAL'
    result['evidence_sha256']=evidence;stable(out/'comparison.json',result)
    report=out/'report.md';text=render(result)
    if report.exists():require(report.read_text()==text,'Changed CE report rendering')
    else:report.write_text(text)
    report_evidence={**evidence,str(out/'comparison.json'):digest(out/'comparison.json'),str(out/'report_recipe.json'):digest(out/'report_recipe.json'),str(report):digest(report)}
    if append:append_report(report,ANCHOR,'Objective-matched CE+sameKL versus joint RL: all four epochs',report_evidence,
                            out/'append_transaction',root=ROOT,allowed_base=base)
    files=['report_recipe.json','comparison.json','report.md']
    if append:files.append('append_transaction/audit.json')
    seal={'schema':SCHEMA,'status':result['status'],'recipe':recipe,'appended_to_exp_res':append,
          'files_sha256':{name:digest(out/name) for name in files},'evidence_sha256':report_evidence}
    stable(out/'COMPLETE.json',seal);return seal


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=('build',))
    p.add_argument('--base',type=Path,default=BASE);p.add_argument('--ce-root',type=Path);p.add_argument('--out',type=Path)
    p.add_argument('--append',action='store_true');a=p.parse_args(argv)
    out=Path(a.out or (a.ce_root or a.base/'runs/joint_ce_control')/'report');out.mkdir(parents=True,exist_ok=True)
    with (out/'report.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);result=build(a.base,a.ce_root,out,a.append)
    print(json.dumps({'status':result['status'],'out':str(out),'epochs':4}));return 0

if __name__=='__main__':raise SystemExit(main())
