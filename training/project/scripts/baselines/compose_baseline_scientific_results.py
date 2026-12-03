#!/usr/bin/env python3
"""Compose fixed scientific result tables from sealed aggregates, never raw rows.

The independent frozen index verifies the producer contracts. This consumer
copies point estimates/intervals and preserves all registered arms and epochs.
It never computes a metric, CI, checkpoint choice, population correction or rank.
"""
from __future__ import annotations
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import math
from pathlib import Path
import re
import sys
import time

import finalize_baseline_stories as indexer

ROOT=indexer.ROOT
BASE=indexer.BASE
SCHEMA='usersim_scientific_results_composition_v1'
ANCHOR='usersim-final-scientific-results-20261023'
DOMAINS={'amazon_books':2985,'amazon_movies':3510,'google_local_2021_new_york':10000,
         'kuairand':4000,'kuairec':4800,'mind':4000,'tenrec':2400}
OOD_MODELS=('uniform','decider_v8_zero','sft4375','joint_rl4','usermirrorer_direct','usermirrorer_reasoning','osim_direct','mimesis_reasoning')
PARENT_MODELS=('usermirrorer_direct','qwen25_parent_direct','usermirrorer_reasoning','qwen25_parent_reasoning')
SOURCE_MODELS=('decider_v8_zero','sft4375','joint_rl4','din','kuaisim_response')
RANK_KEYS=('recall_at_5','ndcg_at_5','ndcg_at_10','recall_at_10')
RANK_COUNTS={'amazon_industrial':{'validation':4532,'test':4533},'amazon_games':{'validation':6142,'test':6142},'amazon_office':{'validation':4866,'test':4866}}
TASKS={**{d+'__rating':(d,'rating',n) for d,n in list(DOMAINS.items())[:3]},
       **{'kuairand__'+t:('kuairand',t,n) for t,n in [('click_or_valid_play',800),('complete_view',800),('like',200),('long_view',800),('short_view',800),('watch_ratio',600)]},
       'kuairec__watch_ratio':('kuairec','watch_ratio',4800),'mind__click':('mind','click',4000),
       **{'tenrec__'+t:('tenrec',t,600) for t in ('click','follow','like','share')}}
SOURCE_TASKS={**{'kuaisar__'+t:('kuaisar',t,2000) for t in ('click','like','follow','share','complete_view','short_view','over_duration','long_view','watch_time','watch_ratio')},
              'movielens__rating':('movielens','rating',10000)}
RAW_ATTEMPTS=[]
GUARD_ACTIVE=False
GUARD_INSTALLED=False


def guard(event,args):
    if GUARD_ACTIVE and event=='open' and args and isinstance(args[0],(str,bytes)):
        p=Path(args[0].decode() if isinstance(args[0],bytes) else args[0])
        if p.suffix in indexer.RAW_SUFFIXES:
            RAW_ATTEMPTS.append(str(p));raise PermissionError('Scientific composer cannot open raw rows, arrays or weights')


@contextmanager
def raw_guard():
    global GUARD_ACTIVE,GUARD_INSTALLED
    if not GUARD_INSTALLED:sys.addaudithook(guard);GUARD_INSTALLED=True
    previous=GUARD_ACTIVE;GUARD_ACTIVE=True
    try:yield
    finally:GUARD_ACTIVE=previous


def pointer(*parts):return '/'+ '/'.join(str(x).replace('~','~0').replace('/','~1') for x in parts)


def source_identity():
    return {**indexer.source_identity(),str(Path(__file__).resolve()):indexer.digest(__file__)}


def prepare(base=BASE,out=None):
    base=Path(base).resolve();out=Path(out or base/'runs/scientific_results').resolve()
    index=indexer.verify_recipe(base/'runs/final_stories')
    indexer.require(out.is_relative_to(base) and out!=base/'runs/final_stories','Separate data3 output required')
    recipe=dict(schema=SCHEMA+'_recipe',base=str(base),out=str(out),canonical_root=index['canonical_root'],
                index_recipe_sha256=indexer.digest(base/'runs/final_stories/recipe.json'),
                index_prepared_sha256=indexer.digest(base/'runs/final_stories/PREPARED.json'),
                source_sha256=source_identity(),ood_models=list(OOD_MODELS),parent_models=list(PARENT_MODELS),
                source_models=list(SOURCE_MODELS),ood_domains=DOMAINS,task_counts={k:n for k,(_,_,n) in TASKS.items()},source_task_counts={k:n for k,(_,_,n) in SOURCE_TASKS.items()},
                epochs=[1,2,3,4],selection='All fixed arms/cohorts/epochs; availability only, never performance.',
                raw_policy='No raw SHA scans, labels/predictions parsing, weight reads, scoring, CI recomputation or fitting.',
                appendix='All original component report tables are copied byte-exact with source hashes; original prose is not inherited.',
                append_anchor=ANCHOR)
    out.mkdir(parents=True,exist_ok=True);indexer.stable(out/'recipe.json',recipe)
    indexer.stable(out/'PREPARED.json',dict(schema=SCHEMA+'_prepared',status='PASS',recipe_sha256=indexer.digest(out/'recipe.json'),source_sha256=recipe['source_sha256']))
    return recipe


def verify_recipe(out):
    out=Path(out).resolve();p=indexer.read(out/'recipe.json');s=indexer.read(out/'PREPARED.json')
    indexer.require(p.get('schema')==SCHEMA+'_recipe' and s.get('schema')==SCHEMA+'_prepared' and s.get('status')=='PASS' and
                    s['recipe_sha256']==indexer.digest(out/'recipe.json') and p['source_sha256']==s['source_sha256']==source_identity(),'Scientific composition recipe/source changed')
    indexer.require(p['out']==str(out) and out.is_relative_to(Path(p['base'])) and p['ood_models']==list(OOD_MODELS) and p['parent_models']==list(PARENT_MODELS) and
                    p['source_models']==list(SOURCE_MODELS) and p['epochs']==[1,2,3,4] and p['ood_domains']==DOMAINS and
                    p['task_counts']=={k:n for k,(_,_,n) in TASKS.items()} and p['source_task_counts']=={k:n for k,(_,_,n) in SOURCE_TASKS.items()} and p['append_anchor']==ANCHOR,'Changed declared scientific scope')
    base=Path(p['base']);index=indexer.verify_recipe(base/'runs/final_stories')
    indexer.require(indexer.digest(base/'runs/final_stories/recipe.json')==p['index_recipe_sha256'] and
                    indexer.digest(base/'runs/final_stories/PREPARED.json')==p['index_prepared_sha256'] and index['canonical_root']==p['canonical_root'],'Frozen index registration differs')
    return p,index


class Sources:
    def __init__(self,verifier):self.verifier=verifier;self.cache={};self.used={}
    def load(self,path,schema=None):
        p=Path(path).resolve();key=str(p)
        indexer.require(p.suffix=='.json' and key in self.verifier.verified,'Aggregate is not verified metadata: '+key)
        indexer.require(indexer.digest(p)==self.verifier.verified[key],'Verified aggregate changed: '+key)
        if key not in self.cache:self.cache[key]=indexer.read(p)
        result=self.cache[key]
        if schema:indexer.require(result.get('schema')==schema,'Unknown aggregate schema: '+key)
        self.used[key]=self.verifier.verified[key];return result
    def origin(self,path,pointer):
        p=str(Path(path).resolve());indexer.require(p in self.used,'Origin must be a consumed sealed aggregate')
        obj=self.cache[p]
        for token in pointer.split('/')[1:]:
            token=token.replace('~1','/').replace('~0','~');obj=obj[int(token)] if isinstance(obj,list) else obj[token]
        return dict(path=p,sha256=self.used[p],json_pointer=pointer)


def nullable(value):
    indexer.require(value is None or type(value) in (int,float) and math.isfinite(value),'Nonfinite or nonnumeric aggregate value')
    return value


def metric_row(scope,model,domain,task,n,metric,origin,reason=None):
    row=dict(scope=scope,model=model,domain=domain,task=task,n_questions=n,status='PASS' if metric is not None else 'NA',reason=reason,source=origin)
    fields={'accuracy':'accuracy','macro_f1':'task_mean_macro_f1' if task is None else 'macro_f1','nll':'nll',
            'brier':'brier_multiclass_sum','pearson':'expected_pearson','spearman':'expected_spearman',
            'expected_mae':'expected_mae','rps':'rps_normalized','ece':'top_label_ece_15bins'}
    if metric is not None:indexer.require(metric['n_questions']==n,'Frozen cohort denominator changed')
    for name,key in fields.items():row[name]=nullable(metric.get(key)) if metric is not None else None
    row['numeric_unit']='rating points' if task=='rating' else 'ordinal bin index' if task in ('watch_ratio','watch_time') else 'declared task values'
    return row


def response_rows(sources,path,scope,model_specs,*,domains=None,task_specs=None,unavailable=None):
    """Model specs are fixed (display key, accepted-registry key), not score-sorted."""
    obj=sources.load(path,indexer.COMPARISON_SCHEMA) if Path(path).exists() else None
    rows=[];unavailable=unavailable or {}
    for model,key in model_specs:
        entry=obj['entries'].get(key) if obj else None
        metrics=entry['metrics'] if entry else None
        if metrics:
            indexer.require(metrics['schema']=='usersim_baseline_metrics_v1' and metrics['status']=='PASS','Invalid embedded metric')
            if domains:indexer.require(set(domains)<=set(metrics['domains']),'Accepted model is missing a declared domain')
            if task_specs:indexer.require(set(task_specs)<=set(metrics['tasks']),'Accepted model is missing a declared task')
        if domains:
            for domain,n in domains.items():
                value=metrics['domains'].get(domain) if metrics else None
                origin=sources.origin(path,pointer('entries',key,'metrics','domains',domain) if value is not None else '/entries') if obj else None
                rows.append(metric_row(scope,model,domain,None,n,value,origin,unavailable.get(model,'Source model/cohort unavailable') if value is None else None))
        if task_specs:
            for taskkey,(domain,task,n) in task_specs.items():
                value=metrics['tasks'].get(taskkey) if metrics else None
                origin=sources.origin(path,pointer('entries',key,'metrics','tasks',taskkey) if value is not None else '/entries') if obj else None
                rows.append(metric_row(scope,model,domain,task,n,value,origin,unavailable.get(model,'Source model/cohort unavailable') if value is None else None))
    return rows


def response_ci_rows(sources,path,scope):
    if not Path(path).exists():return []
    data=sources.load(path,indexer.COMPARISON_SCHEMA);rows=[]
    for contrast,pack in data['paired_comparisons'].items():
        indexer.require(pack['seed']==20261022 and pack['resamples']==1000,'Changed fixed response CI recipe')
        for domain,group in pack['domains'].items():
            stats=[('accuracy',None,group['accuracy']),('macro_f1',None,group['mean_task_macro_f1'])]
            stats += [('expected_pearson',task,stat) for task,stat in group['expected_pearson_by_task'].items()]
            for name,task,stat in stats:
                n=group['n_questions']
                if task is not None:
                    model,reference=contrast.split(' minus ');taskkey=domain+'__'+task
                    counts=[data['entries'][key]['metrics']['tasks'][taskkey]['n_questions'] for key in (model,reference)]
                    indexer.require(counts[0]==counts[1] and 0<counts[0]<=n,'Task CI sealed model/reference denominators differ')
                    n=counts[0]
                    if scope=='source_matched':indexer.require(n==SOURCE_TASKS[taskkey][2],'Matched source task CI denominator differs')
                    elif domain in DOMAINS and group['n_questions']==DOMAINS[domain]:indexer.require(n==TASKS[taskkey][2],'OOD task CI denominator differs')
                    elif domain=='mind' and group['n_questions']==3999:indexer.require(task=='click' and n==3999,'Fixed MIND3999 task CI differs')
                rows.append(dict(scope=scope,contrast=contrast,domain=domain,task=task,metric=name,n_questions=n,domain_n_questions=group['n_questions'],
                    delta=nullable(stat['delta_model_minus_reference']),ci95=stat['ci95_percentile'],valid_resamples=stat['valid_resamples'],
                    requested_resamples=stat['requested_resamples'],seed=pack['seed'],source=sources.origin(path,'/paired_comparisons/'+contrast+'/domains/'+domain)))
    return rows


def proper_rows(sources,base):
    out=Path(base)/'runs/proper_score_external';plan=sources.load(out/'plan.json');outcomes=sources.load(out/'branch_outcomes.json');rows=[]
    for branch in ('primary','parent_weight_contrast'):
        expected=[(m,'sft4375') for m in plan['primary']['fixed_model_keys']] if branch=='primary' else plan['parent_weight_contrast']['fixed_contrasts']
        data=sources.load(out/branch/'comparison.json','usersim_proper_score_paired_contrasts_v1') if outcomes[branch]['status']!='BLOCKED' else None
        for model,ref in expected:
            contrast=model+' minus '+ref;groups=data['contrasts'].get(contrast,{}) if data else {}
            for group,n in [('domain:'+d,n) for d,n in DOMAINS.items()]+[('task:'+d+'/'+t,n) for d,t,n in TASKS.values()]:
                stats=groups.get(group,{})
                for metric in (('nll','brier') if group.startswith('domain:') else ('nll','brier','rps','expected_mae')):
                    stat=stats.get(metric)
                    if stat:indexer.require(stat['n_questions']==n and stat['resamples']==1000 and stat['lower_is_better'] is True,'Proper-score CI cohort/recipe differs')
                    rows.append(dict(branch=branch,contrast=contrast,group=group,n_questions=n,metric=metric,
                        status='PASS' if stat else 'NA',reason=None if stat else 'Not available or metric not defined for this task; no imputation',
                        model_mean=nullable(stat['model_mean']) if stat else None,reference_mean=nullable(stat['reference_mean']) if stat else None,
                        delta=nullable(stat['delta_model_minus_reference']) if stat else None,ci95=stat['ci95_percentile'] if stat else None,
                        resamples=1000,seed=20261022,lower_is_better=True,
                        source=sources.origin(out/branch/'comparison.json',pointer('contrasts',contrast,group,metric) if stat else '/contrasts') if data else sources.origin(out/'branch_outcomes.json','/'+branch)))
    return rows


def ce_rows(sources,base):
    path=Path(base)/'runs/joint_ce_control/report/comparison.json';data=sources.load(path,'matched_joint_ce_four_epoch_report_v1')
    indexer.require(set(data['epochs'])=={'1','2','3','4'},'Four fixed CE epochs required')
    response=[];ci=[];ranking=[]
    for epoch in range(1,5):
        pack=data['epochs'][str(epoch)];prefix='/epochs/'+str(epoch)
        expected={(d,v,s) for d in RANK_COUNTS for v in ('A','C') for s in ('validation','test')}
        keys=[(m['domain'],m['variant'],m['split']) for m in pack['tiger']]
        indexer.require(len(keys)==12 and set(keys)==expected,'CE embedded comparison omits/duplicates a fixed ranking cohort')
        index_path=Path(base)/f'runs/joint_ce_control/epoch_evaluations/epoch{epoch}/metrics_index.json'
        epoch_index=sources.load(index_path,'matched_ce_epoch_evaluation_index_v1')
        index_keys=[(m['domain'],m['variant'],m['split']) for m in epoch_index['tiger']]
        indexer.require(epoch_index['epoch']==epoch and len(index_keys)==12 and set(index_keys)==expected,'CE epoch index cohort identity differs')
        indexed={(m['domain'],m['variant'],m['split']):m for m in epoch_index['tiger']}
        for model,metrics,pointer in [('sft4375',data['sft'],'/sft'),('joint_rl_epoch'+str(epoch),pack['rl_ood'],prefix+'/rl_ood'),('matched_ce_epoch'+str(epoch),pack['ce_ood'],prefix+'/ce_ood')]:
            indexer.require(metrics['n_questions']==31695,'CE response coverage differs')
            for domain,n in DOMAINS.items():
                row=metric_row('matched_ce_same_epoch',model,domain,None,n,metrics['domains'][domain],sources.origin(path,pointer+'/domains/'+domain));row['epoch']=epoch;response.append(row)
            for taskkey,(domain,task,n) in TASKS.items():
                row=metric_row('matched_ce_same_epoch_task',model,domain,task,n,metrics['tasks'][taskkey],sources.origin(path,pointer+'/tasks/'+taskkey));row['epoch']=epoch;response.append(row)
        for contrast,pair in pack['paired_ood'].items():
            indexer.require(pair['resamples']==1000 and pair['seed']==20261022,'Changed CE response CI recipe')
            for domain,g in pair['domains'].items():
                for metric,task,stat in [('accuracy',None,g['accuracy']),('macro_f1',None,g['mean_task_macro_f1'])]+[('expected_pearson',t,v) for t,v in g['expected_pearson_by_task'].items()]:
                    n=g['n_questions']
                    if task is not None:
                        taskkey=domain+'__'+task
                        counts=[q['tasks'][taskkey]['n_questions'] for q in (data['sft'],pack['rl_ood'],pack['ce_ood'])]
                        indexer.require(counts[0]==counts[1]==counts[2]==TASKS[taskkey][2] and g['n_questions']==DOMAINS[domain], 'CE same-epoch task/domain CI denominators differ')
                        n=counts[0]
                    ci.append(dict(epoch=epoch,scope='matched_ce',contrast=contrast,domain=domain,task=task,metric=metric,n_questions=n,domain_n_questions=g['n_questions'],
                        delta=nullable(stat['delta_model_minus_reference']),ci95=stat['ci95_percentile'],valid_resamples=stat['valid_resamples'],
                        requested_resamples=stat['requested_resamples'],seed=pair['seed'],source=sources.origin(path,prefix+'/paired_ood/'+contrast+'/domains/'+domain)))
        for i,metric in enumerate(pack['tiger']):
            key=(metric['domain'],metric['variant'],metric['split']);entry=indexed[key]
            indexer.require(metric.get('schema')=='matched_ce_same_kl_tiger_comparison_v1' and metric.get('status')=='PASS' and metric['epoch']==epoch and
                metric['n_questions']==entry['n_questions']==RANK_COUNTS[key[0]][key[2]] and metric['metric_unit']=='author_sid_exact_match' and
                metric['pool_recall_invariant'] is True and {'tiger','matched_ce_epoch'+str(epoch)}<=set(metric['models']) and
                set(metric['models'])<={'tiger','sft4375','joint_rl_epoch'+str(epoch),'matched_ce_epoch'+str(epoch)}, 'CE embedded ranking schema/epoch/model/denominator differs')
            canonical=sources.load(entry['metrics']['path'],'matched_ce_same_kl_tiger_comparison_v1')
            indexer.require(entry['metrics']['sha256']==sources.used[str(Path(entry['metrics']['path']).resolve())] and metric==canonical,
                'CE embedded comparison differs from exact epoch-index sealed metric')
            for model in ('tiger','sft4375','joint_rl_epoch'+str(epoch),'matched_ce_epoch'+str(epoch)):
                values=metric['models'].get(model)
                ranking.append(dict(scope='matched_ce_tiger',epoch=epoch,domain=metric['domain'],variant=metric['variant'],split=metric['split'],
                    metric_unit='author_sid_group',model=model,n_questions=metric['n_questions'],status='PASS' if values else 'NA',
                    values={k:nullable(values[k]) if values else None for k in RANK_KEYS},reason=None if values else metric.get('unavailable_references',{}).get(model,'Unavailable sealed reference'),
                    source=sources.origin(path,prefix+'/tiger/'+str(i)),stored_contrasts=metric.get('matched_contrasts',{})))
    return response,ci,ranking


def markdown_tables(text):
    tables=[];current=[]
    for line in text.splitlines(keepends=True):
        if line.lstrip().startswith('|'):current.append(line)
        elif current:tables.append(''.join(current));current=[]
    if current:tables.append(''.join(current))
    return tables


def collect(base,sources,component_details):
    r=Path(base)/'runs';tables={};ci=[]
    primary=r/'finalization/comparison/comparison.json'
    tables['ood_domains']=response_rows(sources,primary,'ood7',[(k,k) for k in OOD_MODELS],domains=DOMAINS)
    tables['ood_tasks']=response_rows(sources,primary,'ood7',[(k,k) for k in OOD_MODELS],task_specs=TASKS)
    tables['source_full_controls']=[]
    for domain,n in [('kuaisar',196165),('movielens',10000)]:
        tables['source_full_controls']+=response_rows(sources,primary,'source_full',[(m+'_'+domain,m+'_'+domain) for m in ('din','kuaisim_response')],domains={domain:n})
    matched=r/'source_main_supplement_recovery_v2/comparison/comparison.json';tables['source_matched']=[];tables['source_matched_tasks']=[]
    for domain,n in [('kuaisar',20000),('movielens',10000)]:
        tables['source_matched']+=response_rows(sources,matched,'matched30000',[(m,m+'_'+domain) for m in SOURCE_MODELS],domains={domain:n})
        tables['source_matched_tasks']+=response_rows(sources,matched,'matched30000',[(m,m+'_'+domain) for m in SOURCE_MODELS],task_specs={k:v for k,v in SOURCE_TASKS.items() if v[0]==domain})
    diag=r/'finalization/exclude_known_event_overlap/comparison/comparison.json'
    tables['mind3999_primary']=response_rows(sources,diag,'mind3999',[(k,k) for k in ('decider_v8_zero','sft4375','joint_rl4','usermirrorer_direct','usermirrorer_reasoning')],domains={'mind':3999})
    parent=r/'parent_supplement/comparison/comparison.json';pdiag=r/'parent_supplement/exclude_known_event_overlap/comparison/comparison.json'
    tables['parent_domains']=response_rows(sources,parent,'parent_weight_full31695',[(k,k) for k in PARENT_MODELS],domains=DOMAINS)
    tables['parent_mind3999']=response_rows(sources,pdiag,'parent_weight_mind3999',[(k,k) for k in PARENT_MODELS],domains={'mind':3999})
    tables['parent_tasks']=response_rows(sources,parent,'parent_weight_full31695',[(k,k) for k in PARENT_MODELS],task_specs=TASKS)
    for path,scope in [(primary,'primary_full'),(matched,'source_matched'),(diag,'mind3999_primary'),(parent,'parent_full'),(pdiag,'mind3999_parent')]:
        ci+=response_ci_rows(sources,path,scope)
    tables['proper_ci']=proper_rows(sources,base)
    tables['ce_response'],ce_ci,tables['ce_ranking']=ce_rows(sources,base);ci+=ce_ci
    tables['response_ci']=ci
    inventory_path=r/'secondary_existing_results/inventory.json';inventory=sources.load(inventory_path,'existing_joint_rl4_secondary_results_inventory_v1')
    tables['rerank_sid_group']=[];tables['rerank_actual_item']=[]
    for i,row in enumerate(inventory['rows']):
        indexer.require(row['metric_unit'] in ('author_sid_exact_match','exact_catalog_item_id') and
                        (row['retriever']=='tiger')==(row['metric_unit']=='author_sid_exact_match'),'Unknown or mixed SID/actual-item metric unit')
        panel='rerank_sid_group' if row['metric_unit']=='author_sid_exact_match' else 'rerank_actual_item'
        for model,values in [('retriever',row['baseline']),('joint_rl4',row['joint_rl4']),('sft4375',row['sft4375'].get('metrics'))]:
            tables[panel].append(dict(scope=panel,retriever=row['retriever'],domain=row['domain'],variant=row['rank_hint_variant'],model=model,
                metric_unit=row['metric_unit'],n_questions=row['n_questions'],status='PASS' if values else 'NA',
                values={k:nullable(values.get(k)) if values else None for k in RANK_KEYS},
                reason=None if values else row['sft4375'].get('reason','Same-pool SFT not available'),source=sources.origin(inventory_path,'/rows/'+str(i)),
                stored_joint_minus_retriever_ci=row['paired_ci_joint_minus_retriever'],stored_joint_minus_sft_ci=row['paired_ci_joint_minus_sft']))
    generic_path=r/'reranker_controls/report/summary.json';generic=sources.load(generic_path,'generic_fixed_tiger_final_report_v1')
    tables['generic_rerank']=[dict(scope='generic_rerank',model=row['model'],domain=row['domain'],variant=row['variant'],metric_unit='author_sid_group',n_questions=row['n'],
        status='PASS' if row['ndcg_at_10'] is not None else 'NA',values={k:nullable(row[k]) for k in RANK_KEYS},source=sources.origin(generic_path,'/rows/'+str(i))) for i,row in enumerate(generic['rows'])]
    tables['generic_rerank_ci']=[]
    expected_paths={str(r/'reranker_controls/metrics'/model/domain/variant/'metrics.json'):(model,domain,variant)
        for model in ('qwen3_reranker_06b','bge_reranker_v2_m3') for domain in RANK_COUNTS for variant in ('A','C')}
    indexer.require({str(Path(p).resolve()) for p in generic['metrics_evidence']}==set(expected_paths),'Missing fixed generic CI source cohort')
    for path,(model,domain,variant) in expected_paths.items():
        metric=sources.load(path,'generic_fixed_tiger_comparison_v1')
        indexer.require(sources.used[path]==generic['metrics_evidence'][path]['sha256'] and metric['status']=='PASS' and
            metric['domain']==domain and metric['variant']==variant and metric['split']=='test' and metric['generic_control']==model and
            metric['n_questions']==RANK_COUNTS[domain]['test'] and metric['metric_unit']=='author_sid_exact_match', 'Generic CI metadata cohort/identity differs')
        indexer.require(set(metric['delta_vs_tiger'])==set(metric['models'])-{'tiger'} and
            set(metric['control_minus_decider'])=={m for m in metric['models'] if m.startswith('decider_')}, 'Generic stored fixed contrast coverage differs')
        tables['generic_rerank_ci'].append(dict(control=model,domain=domain,variant=variant,n_questions=metric['n_questions'],metric_unit=metric['metric_unit'],
            delta_vs_tiger=metric['delta_vs_tiger'],control_minus_decider=metric['control_minus_decider'],source=sources.origin(path,'')))
    history=r/'comparison_history/comparison.json';tables['history_prior']=[]
    for domain,n in DOMAINS.items():
        if domain=='mind':continue
        tables['history_prior']+=response_rows(sources,history,'history_prior_v2',[(m,m+'_'+domain) for m in ('history','decider_v8_zero','sft4375','joint_rl4')],domains={domain:n})
    tables['history_prior'].append(metric_row('history_prior_v2','history','mind',None,4000,None,None,'Positive-only click history lacks a nonclick exposure denominator'))
    tables['response_ci']+=response_ci_rows(sources,history,'history_prior_v2')
    appendix=[]
    for detail in component_details:
        path=Path(detail['report']);key=str(path.resolve())
        indexer.require(key in sources.verifier.verified and indexer.digest(path)==sources.verifier.verified[key],'Unverified component report')
        blocks=markdown_tables(path.read_text());appendix.append(dict(component=detail['key'],path=key,sha256=sources.verifier.verified[key],tables=blocks,
            table_sha256=[hashlib.sha256(block.encode()).hexdigest() for block in blocks]))
    return tables,appendix


def f(value):return 'NA' if value is None else f'{value:.4f}'
def interval(row):
    ci=row.get('ci95');return f(row.get('delta'))+(' ['+', '.join(f(v) for v in ci)+']' if ci is not None else ' [NA]')
def origin(row):
    src=row.get('source');return 'NA' if not src else f"[来源]({src['path']})"
def table(lines,headers,rows):
    lines+=['| '+' | '.join(headers)+' |','| '+' | '.join('---' for _ in headers)+' |']
    lines+=['| '+' | '.join(str(x).replace('|','/').replace('\n',' ') for x in row)+' |' for row in rows];lines+=['']


def render(result):
    t=result['tables'];lines=['# 用户模拟器与下游重排：完整科学结果','',
        f"六项预声明范围科学状态：**{result['planned_scope_status']}**；历史比较覆盖：**{result['historical_comparison_coverage']}**。全部固定arm/cohort/epoch均保留；以下只转录已封存点估计和区间，不是新评分、拟合或模型选择。",'',
        '主问题是：冻结长历史条件下，离散响应概率能否跨域预测行为与评分，并保持概率fidelity；副问题是：这一模型能否改善不改变召回池的推荐重排。两个问题使用不同目标、单位与证据，不互相替代。','',
        'Acc/F1、召回/NDCG/MRR与ECE使用0–1尺度；multiclass Brier sum范围为0–2，相关系数−1–1，NLL和评分误差依各自定义及单位。Acc按题数汇总，多任务域F1按任务等权。CI为来源记录的模型−参考方向。NA不是零，也不替换均匀概率。','',
        '三个评分域使用既定历史长度至少50的测试样本；四个行为域并非所有样本历史均达到50。所有模型保留同一冻结可见history，而非保证包含全部原始历史：源MovieLens原10k-token预算已截短1962/10000条历史，不能把当前保留可见历史误写成原始历史完整。','',
        '## 1. 主线：相同源内查询与七域外泛化','',
        'matched30k仅比较同UID：KuaiSAR每任务无GT配额哈希2000题，MovieLens原十档各1000的均衡10000题；前者保留的是既定条件测试池的抽样分布，后者不代表自然评分先验。完整源内controls另列196165/10000分母。']
    def response_section(title,rows,task=False):
        lines.extend(['',title,''])
        table(lines,['范围','epoch','模型','域 / 任务','N','Acc','Macro-F1','NLL','Brier','期望Pearson','期望Spearman','RPS','期望MAE / 单位','ECE15','状态 / 证据'],
            [[r['scope'],r.get('epoch','—'),r['model'],r['domain']+('/'+str(r['task']) if r['task'] else ''),r['n_questions'],*[f(r[k]) for k in ('accuracy','macro_f1','nll','brier','pearson','spearman','rps')],
              f(r['expected_mae'])+' / '+r['numeric_unit'],f(r['ece']),r['status']+' '+origin(r)] for r in rows])
    response_section('### 同UID源内匹配',t['source_matched'])
    response_section('### 同UID源内：十类动作与MovieLens评分',t['source_matched_tasks'])
    response_section('### 原完整源内response controls：不同分母单列',t['source_full_controls'])
    response_section('### 七域全部31695：所有预声明OOD模型',t['ood_domains'])
    response_section('### 十五个动作/评分任务：期望评分相关性在task内解释',t['ood_tasks'])
    lines+=['## 2. 固定MIND3999诊断与UM父权重控制','',
        'MIND3999只对既定MIND4000共同排除一个已知事件，不替代完整七域，也不证明公开预训练完全洁净。父权重对照在同UM提示/分词器/arm预算下解释权重差异；其与Decider仍非同骨干、容量或训练数据对照。']
    response_section('### 主模型诊断',t['mind3999_primary'])
    response_section('### UM与父权重：全部direct/reasoning、七域',t['parent_domains'])
    response_section('### 父权重固定3999诊断',t['parent_mind3999'])
    response_section('### 父权重各动作/评分任务',t['parent_tasks'])
    lines+=['## 3. 概率fidelity与既定配对区间','',
        '所有区间照抄sealed comparisons，不新增重采样。NLL/Brier/RPS为概率fidelity；期望MAE不是proper distributional score。均衡样本上的结果不能当作人口校准；NLL保留原始logp语义。概率损失CI不能替代F1显著性证据。',
        '', '### Acc/F1与期望Pearson：已有whole-user配对CI','']
    table(lines,['范围','epoch','固定contrast','域 / task','metric','统计量N','整用户重采样域N','Δ模型−参考 [95%CI]','有效/请求重采样','证据'],
        [[r['scope'],r.get('epoch','—'),r['contrast'],r['domain']+('/'+str(r['task']) if r['task'] else ''),r['metric'],r['n_questions'],r['domain_n_questions'],interval(r),str(r['valid_resamples'])+'/'+str(r['requested_resamples']),origin(r)] for r in t['response_ci']])
    lines+=['### 公开模型与父权重：全部预声明proper-score contrasts','']
    table(lines,['分支','固定contrast','group','N','loss','模型 / 参考','Δ模型−参考 [95%CI]','状态 / 证据'],
        [[r['branch'],r['contrast'],r['group'],r['n_questions'],r['metric'],f(r['model_mean'])+' / '+f(r['reference_mean']),interval(r),r['status']+' '+origin(r)] for r in t['proper_ci']])
    lines+=['## 4. 同数据同预算控制：四个固定epoch全部呈现','',
        '历史jointRL实际为detached KL-tilted soft-target CE + .001 KL(policy||冻结SFT4375)。matchedCE仅改GT one-hot target，保留124316×4、ABC3+C1、SFT初始化/参考、global48、10360更新及相同优化预算。下面的same-epoch证据约束训练目标的归因；不能把SFT→joint的一切变化归为RL，也不外推所有RL算法。']
    response_section('### SFT / same-epoch joint / matchedCE：域与细粒度task',t['ce_response'])
    def ranking_section(title,rows):
        lines.extend(['',title,''])
        table(lines,['范围','单位','epoch','检索器','域','A/C','split','模型','N','R@5','N@5','N@10','R@10','状态 / 证据'],
            [[r['scope'],r['metric_unit'],r.get('epoch','—'),r.get('retriever','TIGER'),r['domain'],r['variant'],r.get('split','test'),r['model'],r['n_questions'],
              *[f(r['values'][k]) for k in RANK_KEYS],r['status']+' '+origin(r)] for r in rows])
    ranking_section('### matchedCE与历史same-epoch：SID-group验证/测试全部cohort',t['ce_ranking'])
    lines+=['## 5. 副线：固定自然Top10的推荐重排','',
        '全部自然候选，不补入GT、不seen过滤；GT不在池中仍保留全分母。重排只改变池内顺序，R@10必须不变。通用reranker是相关性迁移分数，不是用户行为概率。TIGER作者SID-group与actual-item严格分表，不能跨表比较百分比提升；30个actual-item池没有同池SFT，真实NA保留。']
    ranking_section('### 两个通用模型与同池对照：TIGER作者SID-group',t['generic_rerank'])
    lines+=['### 全部12份通用重排cohort的既有用户簇配对CI','',
        '以下完整复制各sealed metric的delta_vs_tiger与control_minus_decider；原seed/resamples/unit/delta方向均保留，不新建或重算contrast。','']
    for row in t['generic_rerank_ci']:
        lines += [f"{row['control']} / {row['domain']} / {row['variant']} / N={row['n_questions']}；{origin(row)}",'',
            '```json',__import__('json').dumps({k:row[k] for k in ('delta_vs_tiger','control_minus_decider')},ensure_ascii=False,indent=2,allow_nan=False),'```','']
    ranking_section('### 历史36cohort：TIGER SID-group',t['rerank_sid_group'])
    ranking_section('### 历史36cohort：actual-item精确匹配',t['rerank_actual_item'])
    lines+=['### 已封存ranking contrasts及区间（原对象逐项转录）','']
    for panel in ('ce_ranking','rerank_sid_group','rerank_actual_item'):
        seen=set()
        for r in t[panel]:
            key=(r.get('epoch'),r.get('retriever'),r['domain'],r['variant'],r.get('split'))
            if key in seen:continue
            seen.add(key)
            pack=r.get('stored_contrasts',{}) if panel=='ce_ranking' else dict(joint_minus_retriever=r['stored_joint_minus_retriever_ci'],joint_minus_sft=r['stored_joint_minus_sft_ci'])
            lines += [f"{panel} / {key}；{origin(r)}",'','```json',__import__('json').dumps(pack,ensure_ascii=False,indent=2,allow_nan=False),'```','']
    lines+=['## 6. 历史经验先验与不可推断的范围','']
    response_section('### 六域已封存history prior V2；MIND分母不成立为NA',t['history_prior'])
    lines+=['## 7. 固定contrast的证据叙事','',
        '以下不寻找表现最优的域或epoch，而是逐域引用预先固定jointRL4−SFT4375 contrast。符号仅描述点估计方向；不自动作显著性或因果判断。']
    focal=[r for r in t['response_ci'] if r['scope']=='primary_full' and r['contrast']=='joint_rl4 minus sft4375' and r['metric'] in ('accuracy','macro_f1')]
    for d in DOMAINS:
        records=[r for r in focal if r['domain']==d]
        lines+=['- '+d+'：'+('；'.join(r['metric']+' Δ='+interval(r)+' '+origin(r) for r in records) if records else '该固定contrast的sealed CI不可用，保留NA。')]
    lines+=['', '这组同题结果描述跨域预测差异；UM-parent表回答同骨干权重变化，matchedCE四轮表回答相同额外数据/预算下target构造差异，下游固定池表回答排序用途。它们共同支撑一个受限的一步用户响应模型story，不构成闭环用户模拟器或干预因果能力的证明。','']
    lines += ['- '+s for s in indexer.SCIENCE_BOUNDARIES]
    lines+=['','## 附录：组件原始数值表的byte-exact副本','',
        '仅复制已封存表格，不继承可能过时的自然分布措辞；采样解释以上述独立更正为准。每个表的完整SHA保留在results.json。']
    for item in result['component_table_copies']:
        lines += ['',f"### {item['component']}（[封存原表]({item['path']})）",'']
        lines += item['tables']
    return '\n'.join(lines)+'\n'


def gate(out):
    recipe,index=verify_recipe(out);snapshots=[indexer.inspect_component(s) for s in index['components']]
    waiting=[s['key'] for s in snapshots if not s['terminal']];recovery=[s['key'] for s in snapshots if s['status']=='NEEDS_RECOVERY']
    state=dict(schema=SCHEMA+'_status',status='NEEDS_RECOVERY' if recovery else 'WAITING' if waiting else 'READY',
               waiting_for=waiting,needs_recovery=recovery,components=snapshots,at=indexer.now(),no_scoring_or_CI=True)
    indexer.atomic(Path(out)/'STATUS.json',state)
    if waiting:indexer.atomic(Path(out)/'WAITING.json',state)
    return recipe,index,state


def _finalize(out,append=False):
    out=Path(out).resolve();recipe,index,state=gate(out)
    if state['status']!='READY':return state
    verifier=indexer.Verifier(recipe['base'],recipe['canonical_root'])
    details=[indexer.deep_component(s,verifier,recipe['base'],recipe['canonical_root']) for s in index['components']]
    supplement=indexer.supplementary(verifier,recipe['base']);sources=Sources(verifier)
    tables,copies=collect(recipe['base'],sources,details)
    scientific='PARTIAL' if any(s['scientific_status']!='PASS' for s in details) else 'PASS'
    historical='PARTIAL' if supplement['existing_rerank']['actual_item_sft_missing'] else 'PASS'
    result=dict(schema=SCHEMA,status=scientific,planned_scope_status=scientific,historical_comparison_coverage=historical,
                recipe_sha256=indexer.digest(out/'recipe.json'),tables=tables,component_table_copies=copies,components=details,
                sources_sha256=sources.used,scientific_boundaries=list(indexer.SCIENCE_BOUNDARIES),
                raw_files_opened=RAW_ATTEMPTS,no_metric_or_CI_recomputation=True,no_test_selection=True,
                inherited_transitive_raw_evidence=verifier.inherited)
    indexer.require(not RAW_ATTEMPTS,'Raw open attempted')
    indexer.stable(out/'results.json',result);body=render(result)
    if (out/'report.md').exists():indexer.require((out/'report.md').read_text()==body,'Changed sealed scientific report')
    else:(out/'report.md').write_text(body)
    if not append:
        review=dict(schema=SCHEMA+'_review',status='REVIEW_READY',scientific_status=scientific,
                    files_sha256={n:indexer.digest(out/n) for n in ('results.json','report.md')},canonical_append_performed=False)
        indexer.stable(out/'REVIEW_READY.json',review);return review
    evidence={str(out/n):indexer.digest(out/n) for n in ('recipe.json','PREPARED.json','results.json','report.md')}
    evidence.update({s['marker']:s['marker_sha256'] for s in details})
    from append_external_report import append_report
    append_report(out/'report.md',ANCHOR,'用户模拟器与重排：完整数值与科学边界',evidence,out/'append_transaction',root=recipe['canonical_root'],allowed_base=recipe['base'])
    indexer.validate_append(indexer.Verifier(recipe['base'],recipe['canonical_root']),out/'report.md',out/'append_transaction',ANCHOR,recipe['canonical_root'])
    seal=dict(schema=SCHEMA,status=scientific,planned_scope_status=scientific,historical_comparison_coverage=historical,
              recipe_sha256=indexer.digest(out/'recipe.json'),appended_to_exp_res=True,
              component_seals_sha256={s['key']:s['marker_sha256'] for s in details},
              files_sha256={n:indexer.digest(out/n) for n in ('recipe.json','PREPARED.json','results.json','report.md','append_transaction/audit.json')},evidence_sha256=evidence)
    indexer.stable(out/'COMPLETE.json',seal);return seal


def finalize(out,append=False):
    with raw_guard():return _finalize(out,append)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=('prepare','status','finalize','watch'))
    p.add_argument('--base',type=Path,default=BASE);p.add_argument('--out',type=Path);p.add_argument('--append',action='store_true');p.add_argument('--poll-seconds',type=float,default=30)
    a=p.parse_args(argv);out=(a.out or a.base/'runs/scientific_results').resolve()
    indexer.require(0<a.poll_seconds<=30,'Poll limit is30seconds')
    if a.mode=='prepare':prepare(a.base,out);print('PREPARED');return 0
    with (out/'compose.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            try:result=gate(out)[2] if a.mode=='status' else finalize(out,a.append)
            except Exception as exc:
                indexer.atomic(out/'ERROR.json',dict(schema=SCHEMA+'_error',status='FAIL',type=type(exc).__name__,message=str(exc),at=indexer.now()));raise
            print(__import__('json').dumps({k:result[k] for k in ('status','scientific_status','waiting_for','needs_recovery') if k in result}),flush=True)
            if a.mode!='watch' or result['status']!='WAITING':return 1 if result['status']=='NEEDS_RECOVERY' else 0
            time.sleep(a.poll_seconds)


if __name__=='__main__':raise SystemExit(main())
