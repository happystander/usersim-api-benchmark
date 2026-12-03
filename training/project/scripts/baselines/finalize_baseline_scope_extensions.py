#!/usr/bin/env python3
"""Consume all four declared extensions without scoring or altering old scopes.

Only sealed aggregate JSON/Markdown and producer metadata are read. Transitive
raw evidence is inherited explicitly; labels/predictions/arrays/weights cannot
be opened by this independent consumer. Canonical writes use the frozen append
transaction and never rewrite the earlier six-scope reports.
"""
from __future__ import annotations
import argparse
from contextlib import contextmanager
import fcntl
import math
import os
import re
from pathlib import Path
import sys
import time

import finalize_baseline_stories as proof
from append_external_report import append_report

ROOT=Path(__file__).resolve().parents[2]
BASE=Path('/data3/lyq/usersim_baselines_20261022')
OUT=BASE/'runs/baseline_scope_extensions_20261023/finalization'
DESIGN=BASE/'runs/baseline_scope_extensions_20261023/design.json'
SCHEMA='usersim_all_declared_baseline_scope_extensions_v1'
CORE_SCHEMA='usersim_scientific_results_composition_v2_native_config_recovery'
MTL_SCHEMA='matched_source_mmoe_ple_response_campaign_v1_report'
PRIOR_SCHEMA='train_only_task_prior_laplace1_report_v1'
SFT_SCHEMA='cross_retriever_sft4375_same_pool_supplement_v1_report'
EMPTY_SCHEMA='usersim_empty_visible_history_two_policy_supplement_v1'
FUSION_SCHEMA='validation_only_tiger_sft_convex_fusion_v2_resolved_label_root'
CORE_KEYS={'primary','source_matched','proper_scores','parent_weights','generic_rerank','matched_ce'}
EXTENSION_KEYS={'multitask_response','cross_retriever_sft','no_history_ablation','tiger_sft_simple_fusion'}
COUNTS={'full':{'kuaisar':196165,'movielens':10000},'matched':{'kuaisar':20000,'movielens':10000}}
OOD={'kuairand':4000,'kuairec':4800,'mind':4000,'tenrec':2400,'amazon_movies':3510,'amazon_books':2985,'google_local_2021_new_york':10000}
OOD_TASKS={**{d+'__rating':n for d,n in OOD.items() if d not in ('kuairand','kuairec','mind','tenrec')},
    **{'kuairand__'+t:n for t,n in {'click_or_valid_play':800,'complete_view':800,'like':200,'long_view':800,'short_view':800,'watch_ratio':600}.items()},
    'kuairec__watch_ratio':4800,'mind__click':4000,**{'tenrec__'+t:600 for t in ('click','follow','like','share')}}
AMAZON={'amazon_industrial':4533,'amazon_games':6142,'amazon_office':4866}
TASKS=('click','like','follow','share','complete_view','short_view','over_duration','long_view','watch_time','watch_ratio')
RANK_KEYS=('recall_at_1','recall_at_5','recall_at_10','ndcg_at_5','ndcg_at_10','mrr_at_pool')
ANCHOR='usersim-all-baseline-scope-extensions-20261023'
APPENDS={'mtl':('usersim-mmoe-ple-source-controls-20261023','MMoE / PLE 源内概率对照'),
 'prior':('usersim-train-only-task-prior-laplace1-20261023','仅训练集拟合的任务概率先验'),
 'sft':('usersim-cross-retriever-sft4375-same-pool-20261023','五召回器原候选池上的 SFT4375 对照')}
RAW_ATTEMPTS=[]
GUARD_ACTIVE=False
GUARD_INSTALLED=False
read,sha,require,stable,atomic=proof.read,proof.digest,proof.require,proof.stable,proof.atomic


def guard(event,args):
    if GUARD_ACTIVE and event=='open' and args and isinstance(args[0],(str,bytes,os.PathLike)):
        p=Path(os.fsdecode(args[0]))
        if p.suffix in proof.RAW_SUFFIXES:
            RAW_ATTEMPTS.append(str(p));raise PermissionError('Extension consumer must not open raw labels/predictions/arrays/weights')


@contextmanager
def raw_guard():
    global GUARD_ACTIVE,GUARD_INSTALLED
    if not GUARD_INSTALLED:sys.addaudithook(guard);GUARD_INSTALLED=True
    previous=GUARD_ACTIVE;GUARD_ACTIVE=True
    try:yield
    finally:GUARD_ACTIVE=previous


def source_identity():
    paths=[Path(__file__),ROOT/'scripts/baselines/finalize_baseline_stories.py',
      ROOT/'scripts/baselines/append_external_report.py',ROOT/'scripts/append_mixed_experiment_report.py']
    return {str(p.resolve()):sha(p) for p in paths}


def specifications(base,prior_report,fusion_root):
    r=Path(base)/'runs'
    return [dict(key='core',directory=str(r/'scientific_results_v2'),marker='COMPLETE.json',schema=CORE_SCHEMA,
                 aggregate='results.json',append_anchor='usersim-final-scientific-results-20261023-native-config-recovery-v2'),
      dict(key='mtl',directory=str(r/'response_mtl/report'),marker='COMPLETE.json',schema=MTL_SCHEMA,aggregate='results.json'),
      dict(key='prior',directory=str(Path(prior_report).resolve()),marker='COMPLETE.json',schema=PRIOR_SCHEMA,aggregate='results.json'),
      dict(key='sft',directory=str(r/'cross_retriever_sft_supplement_20261023/report'),marker='COMPLETE.json',schema=SFT_SCHEMA,aggregate='comparison.json'),
      dict(key='empty',directory=str(r/'empty_history_ood_20261023/report'),marker='COMPLETE.json',schema=EMPTY_SCHEMA+'_report_seal',aggregate='summary.json',
           extra_marker='APPEND_COMPLETE.json',append_anchor='usersim-two-policy-empty-history-ood-20261023'),
      dict(key='fusion',directory=str(Path(fusion_root).resolve()/'report'),marker='COMPLETE.json',schema=FUSION_SCHEMA+'_report_complete',aggregate='results.json',
           extra_marker='../APPENDED.json',append_anchor='tiger-sft-validation-fusion-20261023')]


def validate_design(data):
    require(data.get('schema')=='baseline_scope_extension_design_v1' and set(data['original_scopes'])==CORE_KEYS and
        {x['key'] for x in data['extensions']}==EXTENSION_KEYS and len(data['extensions'])==4,'Unknown or narrowed declared extension design')
    methods={x['key']:set(x['methods']) for x in data['extensions']}
    require(methods=={'multitask_response':{'mmoe','ple','train_only_task_prior_laplace1'},'cross_retriever_sft':{'same_pool_sft4375'},
        'no_history_ablation':{'sft4375_empty_history','joint_rl4_empty_history'},'tiger_sft_simple_fusion':{'validation_tuned_convex_sft_tiger_fusion'}},'Changed fixed extension methods')
    require(data['new_hyperparameter_fitting_uses_test_labels'] is False and data['frozen_core_recipes_modified'] is False and
        data['do_not_mark_full_goal_complete_until_selected_extensions_are_real_and_verified'] is True,'Changed leakage/completion contract')


def source_cohorts(base):
    """Pin already-frozen cohort metadata, never the underlying input/GT bytes."""
    result={}
    for scope,domains in COUNTS.items():
        for domain,n in domains.items():
            directory=Path(base)/'runs/data'/('source_test' if scope=='full' else 'source_test_main30000')/domain
            ready=read(directory/'READY.json');complete=read(directory/'COMPLETE')
            require(ready['schema']==('usersim_baseline_source_test_domain_v1' if scope=='full' else 'usersim_matched_source_domain_v1') and
                ready['rows']==n and ready['domain']==domain and ready['inputs']['rows']==n and
                Path(ready['inputs']['path']).resolve()==directory/'inputs.jsonl','Frozen source cohort metadata changed')
            pins={str(directory/f):sha(directory/f) for f in ('READY.json','COMPLETE')}
            if scope=='full':
                require(complete=={'manifest_sha256':sha(directory/'READY.json')} and ready['labels']['rows']==n and
                    Path(ready['labels']['path']).resolve()==directory/'labels.jsonl','Full source cohort seal changed')
                labels=ready['labels']['sha256']
            else:
                ls=read(directory/'LABELS_READY.json');pins[str(directory/'LABELS_READY.json')]=sha(directory/'LABELS_READY.json')
                require(ls['schema']=='usersim_matched_source_domain_sidecar_v1' and ls['status']=='PASS' and ls['rows']==n and
                    ls['labels_used_for_selection'] is False and complete['status']=='PASS' and
                    complete['files_sha256']['READY.json']==sha(directory/'READY.json') and
                    complete['files_sha256']['LABELS_READY.json']==sha(directory/'LABELS_READY.json') and
                    complete['files_sha256']['labels.jsonl']==ls['labels_sha256'],'Matched source cohort seal changed')
                labels=ls['labels_sha256']
            result[scope+'/'+domain]=dict(inputs_sha256=ready['inputs']['sha256'],labels_sha256=labels,metadata_sha256=pins,n_questions=n)
    return result


def make_recipe(base,prior_report,fusion_root,out=None,root=ROOT,design=None):
    base,prior_report,fusion_root,root=map(lambda p:Path(p).resolve(),(base,prior_report,fusion_root,root))
    out=Path(out or base/'runs/baseline_scope_extensions_20261023/finalization').resolve()
    design=Path(design or base/'runs/baseline_scope_extensions_20261023/design.json').resolve()
    require(out.is_relative_to(base) and prior_report.is_relative_to(base) and fusion_root.is_relative_to(base) and design.is_relative_to(base),
        'All new outputs and explicit prior/fusion products must reside on data3')
    require(prior_report.name=='report' and prior_report.parent!=fusion_root,'Explicit independent prior report directory is mandatory')
    data=read(design);validate_design(data)
    for p,h in data['input_design_evidence'].items():require(sha(p)==h,'Changed declared study/catalog design evidence')
    return dict(schema=SCHEMA+'_recipe',base=str(base),canonical_root=str(root),out=str(out),design_path=str(design),design_sha256=sha(design),
        prior_report=str(prior_report),fusion_root=str(fusion_root),components=specifications(base,prior_report,fusion_root),source_cohorts=source_cohorts(base),
        source_sha256=source_identity(),append_anchor=ANCHOR,component_appends=APPENDS,required_extension_keys=sorted(EXTENSION_KEYS),
        raw_policy='No raw SHA scans or parsing; producer-declared transitive raw pins inherited explicitly. No fitting/scoring/selection.',
        prior_optional=False,all_declared_cohorts_required=True,original_six_scope_scientific_status_preserved=True,
        expected=dict(source_counts=COUNTS,ood=OOD,amazon=AMAZON,sft_cohorts=30,sft_cohort_questions=155410,sft_unique_author_queries=15541,
                      empty_policies=['sft4375','joint_rl4'],empty_rows_per_policy=31695,fusion_cohorts=6))


def prepare(base,prior_report,fusion_root,out=None,root=ROOT,design=None):
    recipe=make_recipe(base,prior_report,fusion_root,out,root,design);out=Path(recipe['out'])
    stable(out/'recipe.json',recipe);stable(out/'PREPARED.json',dict(schema=SCHEMA+'_prepared',status='PASS',recipe_sha256=sha(out/'recipe.json'),source_sha256=source_identity()))
    return recipe


def verify_recipe(out):
    out=Path(out).resolve();p=read(out/'recipe.json');seal=read(out/'PREPARED.json')
    require(p.get('schema')==SCHEMA+'_recipe' and seal.get('schema')==SCHEMA+'_prepared' and seal.get('status')=='PASS' and
        seal['recipe_sha256']==sha(out/'recipe.json') and p['source_sha256']==seal['source_sha256']==source_identity(),'Changed extension recipe/source')
    expected=make_recipe(p['base'],p['prior_report'],p['fusion_root'],out,p['canonical_root'],p['design_path'])
    # JSON serialization changes tuple values to lists; compare canonical JSON.
    require(proof.hash_bytes(__import__('json').dumps(p,sort_keys=True).encode())==proof.hash_bytes(__import__('json').dumps(expected,sort_keys=True).encode()),
        'Changed fixed extension paths, scope, gates or append anchors')
    return p


def gate_recipe(recipe):
    missing=[];bad=[]
    for spec in recipe['components']:
        directory=Path(spec['directory'])
        markers=[directory/spec['marker']]+([directory/spec['extra_marker']] if 'extra_marker' in spec else [])
        for p in markers:
            if not p.exists():missing.append(str(p));continue
            obj=read(p)
            allowed=('PASS','PARTIAL') if spec['key']=='core' and p==markers[0] else ('PASS',)
            if obj.get('status') not in allowed:bad.append(dict(path=str(p),status=obj.get('status')))
            if p==markers[0] and obj.get('schema')!=spec['schema']:bad.append(dict(path=str(p),error='unknown_schema'))
    return dict(schema=SCHEMA+'_status',status='NEEDS_RECOVERY' if bad else 'WAITING' if missing else 'READY',waiting_for=missing,needs_recovery=bad,
                expected_components=6,expected_extension_groups=4,prior_required=True)


def terminal(out):
    recipe=verify_recipe(out);state=gate_recipe(recipe)
    if state['status']!='READY':atomic(Path(out)/'STATUS.json',state)
    return recipe,state


def finite_tree(value):
    if isinstance(value,float):require(math.isfinite(value),'Nonfinite aggregate')
    elif isinstance(value,dict):
        for item in value.values():finite_tree(item)
    elif isinstance(value,list):
        for item in value:finite_tree(item)


def validate_response(metric,domain,n,scope):
    require(metric.get('schema')=='usersim_baseline_metrics_v1' and metric.get('status')=='PASS' and metric['n_questions']==n and
        set(metric['domains'])=={domain} and metric['domains'][domain]['n_questions']==n,'Response metric denominator/domain/schema differs')
    expected={domain+'__'+t for t in (TASKS if domain=='kuaisar' else ('rating',))}
    require(set(metric['tasks'])==expected and sum(t['n_questions'] for t in metric['tasks'].values())==n and
        all(t['n_questions']>0 for t in metric['tasks'].values()),'Response task coverage differs')
    if scope=='matched' and domain=='kuaisar':require(all(t['n_questions']==2000 for t in metric['tasks'].values()),'Matched task denominator differs')
    require(set(metric['sources_sha256'])>={'inputs','labels'},'Metric lacks frozen input/GT identity')
    finite_tree(metric)


def verify_response_origins(obj,verifier,directory,cohorts):
    """Resolve real embedded metric pointers; compact inputs need not byte-match."""
    for panel,models in obj['results'].items():
        require(panel in cohorts,'Unknown source cohort bridge');cohort=cohorts[panel]
        verifier.mapping(cohort['metadata_sha256'],directory)
        bridges=[]
        for entry in models.values():
            source=entry.get('metric_source',entry.get('metrics'))
            require(isinstance(source,dict) and set(source)>={'path','sha256'},'Response aggregate lacks a real metric source')
            path=Path(source['path']).resolve();require(path.suffix=='.json','Metric origin must be aggregate JSON, never row payload')
            verifier.pin(str(path),source['sha256'],directory,direct=True)
            value=read(path);pointer=source.get('json_pointer','');require(pointer=='' or pointer.startswith('/'),'Invalid metric JSON pointer')
            for token in pointer.split('/')[1:]:
                token=token.replace('~1','/').replace('~0','~');value=value[int(token)] if isinstance(value,list) else value[token]
            require(value==entry['all_metrics'],'Copied response numbers differ from the actual sealed metric origin')
            sources=entry['all_metrics']['sources_sha256']
            bridge=entry.get('input_bridge',dict(original_inputs_sha256=sources['inputs'],metric_inputs_sha256=sources['inputs'],
                labels_sha256=sources['labels'],predictions_sha256=sources['predictions']))
            require(bridge['metric_inputs_sha256']==sources['inputs'] and bridge['labels_sha256']==sources['labels'] and
                bridge['predictions_sha256']==sources['predictions'] and bridge['original_inputs_sha256']==cohort['inputs_sha256'] and
                bridge['labels_sha256']==cohort['labels_sha256'],'Response input/label/prediction bridge differs from metric or fixed cohort')
            if 'input_bridge' in entry:bridges.append(bridge)
        if obj['schema']==MTL_SCHEMA:
            require(obj.get('matched_input_bridge_verified') is True and len(bridges)==len(models) and
                all(b['original_inputs_sha256']==bridges[0]['original_inputs_sha256'] and b['labels_sha256']==bridges[0]['labels_sha256'] for b in bridges),
                'MTL original-input/compact-score bridge is not complete or matched')


def response_tables(obj,*,prior=False):
    require(obj['status']=='PASS' and set(obj['results'])=={s+'/'+d for s in COUNTS for d in COUNTS[s]},'Missing full/matched source-domain panel')
    rows=[]
    for scope,domains in COUNTS.items():
        for domain,n in domains.items():
            models=obj['results'][scope+'/'+domain]
            expected={'train_only_task_prior_laplace1'} if prior else ({'mmoe','ple','din','kuaisim_response'} if scope=='full' else
                {'mmoe','ple',*[k+'_'+domain for k in ('decider_v8_zero','sft4375','joint_rl4','din','kuaisim_response')]})
            require(set(models)==expected,'Missing fixed prior/MTL/reference model panel')
            for model,entry in models.items():
                metric=entry['all_metrics'];validate_response(metric,domain,n,scope)
                rows.append(dict(scope=scope,domain=domain,model=model,n_questions=n,metrics=metric['domains'][domain],tasks=metric['tasks']))
    if prior:require(obj['alpha']==1 and obj['fit_scope']=='train_only' and obj['validation_or_test_labels_used_for_fitting'] is False,'Prior fitted outside fixed train-only alpha1 recipe')
    return rows


def validate_sft(obj):
    require(obj['schema']==SFT_SCHEMA and obj['status']=='PASS' and obj['n_cohorts']==30 and obj['n_cohort_questions']==155410 and obj['n_author_queries']==15541,
        'SFT supplement narrowed full cohort denominator')
    expected={(r,d,v) for r in ('sasrec','caser','gru4rec','hstu','letter') for d in AMAZON for v in ('A','C')};seen=set();rows=[]
    for entry in obj['entries']:
        spec=entry['cohort'];key=(spec['retriever'],spec['domain'],spec['variant']);require(key in expected and key not in seen,'Duplicate or unknown SFT cohort');seen.add(key)
        require(entry['status']=='PASS' and entry['n_questions']==AMAZON[key[1]] and entry['metric_unit']=='exact_catalog_item_id' and
            entry['top10_recall_invariant'] is True and set(entry['models'])=={'retriever','sft4375','joint_rl4'},'Wrong SFT unit/model/N')
        require(set(entry['contrasts'])=={'sft4375_minus_retriever','joint_rl4_minus_retriever','joint_rl4_minus_sft4375'},'Missing same-pool paired contrast')
        for ci in entry['contrasts'].values():require(ci['resamples']==2000 and ci['seed']==42 and set(ci['intervals'])==set(RANK_KEYS),'SFT bootstrap recipe/metric coverage differs')
        for model,metric in entry['models'].items():rows.append(dict(retriever=key[0],domain=key[1],variant=key[2],model=model,n_questions=entry['n_questions'],metrics=metric))
    require(seen==expected,'Missing mandatory same-pool SFT cohort');finite_tree(obj);return rows


def validate_empty(obj,eligibility,eligibility_sha256):
    require(obj['schema']=='usersim_empty_history_same_policy_comparison_v1' and obj['status']=='PASS' and
        set(obj['entries'])=={p+'_'+c for p in ('sft4375','joint_rl4') for c in ('empty','full')},'Missing empty-history arm')
    require(obj['recipe']['resamples']==1000 and obj['recipe']['seed']==20261022 and obj['labels_opened_only_after_all_prediction_seals'] is True,'Ablation statistics/eligibility recipe differs')
    bridge=obj['recipe']['intervention']
    fields={'row_uid','id','domain','dataset','task','user_id','question','options','option_values','ordered','context_prefix','target_item'}
    require(bridge['n_rows']==31695 and bridge['input_scopes_different'] is True and bridge['history_intervention_only'] is True and
        set(bridge['invariant_fields'])==fields and len(bridge['invariant_fields'])==len(fields) and
        isinstance(bridge['uid_sha256'],str) and re.fullmatch('[0-9a-f]{64}',bridge['uid_sha256']) is not None,'Missing or changed full/empty semantic intervention bridge')
    require(eligibility['schema']=='usersim_empty_history_same_policy_comparison_v1_eligibility' and eligibility['status']=='PASS' and
        eligibility['all_four_conditions_complete'] is True and eligibility['labels_opened'] is False and eligibility['recipe']==obj['recipe'] and
        eligibility['context_bridge']==bridge and obj['eligibility_sha256']==eligibility_sha256,'Ablation eligibility is not sealed before GT to the same four conditions/recipe')
    contrasts={p+'_empty minus '+p+'_full' for p in ('sft4375','joint_rl4')}
    require(set(obj['paired_response'])==set(obj['paired_probability'])==contrasts,'Missing ablation paired contrast')
    for entry in obj['entries'].values():
        metric=entry['metrics'];require(metric['schema']=='usersim_baseline_metrics_v1' and metric['status']=='PASS' and metric['n_questions']==31695 and
            {d:m['n_questions'] for d,m in metric['domains'].items()}==OOD and
            {t:m['n_questions'] for t,m in metric['tasks'].items()}==OOD_TASKS,'Ablation dropped original full seven-domain/task rows')
    for policy in ('sft4375','joint_rl4'):
        key=policy+'_empty minus '+policy+'_full';metrics=obj['entries'][policy+'_empty']['metrics']
        reference=obj['entries'][policy+'_full']['metrics'];response=obj['paired_response'][key]
        require(response['seed']==20261022 and response['resamples']==1000 and set(response['domains'])==set(OOD),'Missing fixed ablation response CI domains/recipe')
        for domain,n in OOD.items():
            group=response['domains'][domain]
            expected_tasks={t[len(domain)+2:] for t,value in metrics['tasks'].items() if t.startswith(domain+'__') and 'expected_pearson' in value}
            require(group['n_questions']==n and 0<group['n_users']<=n and set(group['expected_pearson_by_task'])==expected_tasks,'Ablation response CI cohort/task denominator differs')
            for stat in [group['accuracy'],group['mean_task_macro_f1'],*group['expected_pearson_by_task'].values()]:
                require(stat['requested_resamples']==1000 and 0<=stat['valid_resamples']<=1000 and
                    (stat['ci95_percentile'] is None or len(stat['ci95_percentile'])==2),'Incomplete ablation response interval')
        probability=obj['paired_probability'][key]
        groups={**{'domain:'+d:(n,{'nll','brier'}) for d,n in OOD.items()},
            **{'task:'+t.replace('__','/',1):(n,{'nll','brier'}|({'rps','expected_mae'} if 'rps_normalized' in metrics['tasks'][t] else set())) for t,n in OOD_TASKS.items()}}
        require(set(probability)==set(groups),'Missing fixed ablation probability CI domain/task groups')
        for name,(n,names) in groups.items():
            stats=probability[name];require(set(stats)==names,'Missing ablation task probability-loss interval')
            for stat in stats.values():
                require(stat['n_questions']==n and stat['resamples']==1000 and 0<stat['n_users']<=n and
                    stat['lower_is_better'] is True and len(stat['ci95_percentile'])==2,'Ablation probability CI denominator/recipe differs')
        # The proper-loss kernel adds RPS and MAE together only for ordered
        # numeric tasks. Metrics can also expose expected MAE for unordered
        # binary tasks; that does not create a proper-kernel MAE interval.
        require(all(('rps_normalized' in value)==('rps_normalized' in reference['tasks'][task]) for task,value in metrics['tasks'].items()),'Full/empty ordered task semantics differ')
    finite_tree(obj);return obj['entries']


def validate_fusion(obj):
    expected={d+'/'+v for d in AMAZON for v in ('A','C')}
    require(obj['schema']==FUSION_SCHEMA+'_report' and obj['status']=='PASS' and obj['n_cohorts']==6 and obj['n_unique_test_queries']==15541 and
        set(obj['results'])==expected,'Missing full TIGER fusion cohort')
    rows=[]
    for key,m in obj['results'].items():
        domain,variant=key.split('/');require(m['status']=='PASS' and m['domain']==domain and m['variant']==variant and
            m['n_questions']==AMAZON[domain] and m['metric_unit']=='author_sid_exact_match' and m['pool_recall_invariant'] is True and
            set(m['models'])=={'tiger','decider_sft4375','decider_joint_rl4','validation_fusion'} and
            m['alpha'] in [i/10 for i in range(11)],'Fusion model/N/alpha/pool changed')
        require(set(m['delta_vs_tiger'])=={'decider_sft4375','decider_joint_rl4','validation_fusion'} and
            set(m['fusion_minus_reference'])=={'decider_sft4375','decider_joint_rl4'},'Missing fixed fusion paired contrast')
        keys=set(RANK_KEYS[:-1])|{'mrr_at_10'}
        for contrast in [*m['delta_vs_tiger'].values(),*m['fusion_minus_reference'].values()]:
            require(set(contrast['point'])==keys and set(contrast['bootstrap95']['intervals'])==keys and
                all(set(x)=={'low','high'} for x in contrast['bootstrap95']['intervals'].values()),'Incomplete six-metric fusion point/interval coverage')
        for ci in [v['bootstrap95'] for v in m['delta_vs_tiger'].values()]+[v['bootstrap95'] for v in m['fusion_minus_reference'].values()]:
            require(ci['resamples']==2000 and ci['seed']==42 and set(ci['intervals'])==set(RANK_KEYS[:-1])|{'mrr_at_10'},'Fusion bootstrap recipe/metric coverage changed')
        for model,metric in m['models'].items():rows.append(dict(domain=domain,variant=variant,model=model,n_questions=m['n_questions'],alpha=m['alpha'],metrics=metric))
    finite_tree(obj);return rows


def deep_components(recipe):
    verifier=proof.Verifier(recipe['base'],recipe['canonical_root']);details={};values={};tables={}
    for spec in recipe['components']:
        key=spec['key'];directory=Path(spec['directory'])
        required=('report.md',spec['aggregate'])+(('recipe.json','PREPARED.json','append_transaction/audit.json') if key=='core' else ())
        seal=verifier.seal(directory,spec['marker'],schema=spec['schema'],statuses=('PASS','PARTIAL') if key=='core' else ('PASS',),required=required)
        obj=read(directory/spec['aggregate']);finite_tree(obj)
        verifier.mapping(obj.get('evidence_sha256',{}),directory)
        verifier.mapping(obj.get('source_sha256',{}),directory)
        details[key]=dict(directory=str(directory),marker=str(directory/spec['marker']),marker_sha256=sha(directory/spec['marker']),scientific_status=seal.get('scientific_status',seal['status']))
        values[key]=obj
        if key=='core':
            original_recipe=read(directory/'recipe.json');original_prepared=read(directory/'PREPARED.json')
            require(original_recipe['schema']==CORE_SCHEMA+'_recipe' and original_prepared['schema']==CORE_SCHEMA+'_prepared' and
                original_prepared['status']=='PASS' and seal['recipe_sha256']==obj['recipe_sha256']==original_prepared['recipe_sha256']==sha(directory/'recipe.json') and
                original_recipe['source_sha256']==original_prepared['source_sha256'],'Original scientific composition is not sealed to its prepared source/recipe')
            verifier.mapping(original_recipe['source_sha256'],directory)
            require(obj['schema']==CORE_SCHEMA and obj['status']==seal['status'] and obj['planned_scope_status']==seal['planned_scope_status']==seal['status'] and
                {c['key'] for c in obj['components']}==CORE_KEYS and len(obj['components'])==6 and seal['appended_to_exp_res'] is True,'Original six scopes absent or scientific status upgraded')
            require(obj['status']==('PARTIAL' if any(c['scientific_status']!='PASS' for c in obj['components']) else 'PASS'),
                'Execution success upgraded an original scientific PARTIAL component')
            proof.validate_append(verifier,directory/'report.md',directory/'append_transaction',spec['append_anchor'],recipe['canonical_root'])
        elif key in ('mtl','prior'):
            require(obj['schema']==spec['schema'],'Wrong source response aggregate schema')
            verify_response_origins(obj,verifier,directory,recipe['source_cohorts']);tables[key]=response_tables(obj,prior=key=='prior')
        elif key=='sft':tables[key]=validate_sft(obj)
        elif key=='empty':
            require(obj['schema']==EMPTY_SCHEMA+'_report' and obj['original_six_scope_status_preserved'] is True and obj['scientific_status']==values['core']['status'],
                'Empty-history report changed original scientific status')
            stats=directory.parent/'statistics';verifier.seal(stats,schema='usersim_empty_history_same_policy_comparison_v1_seal',required=('comparison.json','ELIGIBLE_BEFORE_GT.json'))
            require(obj['statistics_sha256']==sha(stats/'comparison.json'),'Ablation summary is not bound to statistics')
            values['empty_statistics']=read(stats/'comparison.json')
            tables[key]=validate_empty(values['empty_statistics'],read(stats/'ELIGIBLE_BEFORE_GT.json'),sha(stats/'ELIGIBLE_BEFORE_GT.json'))
            extra=verifier.seal(directory,'APPEND_COMPLETE.json',schema=EMPTY_SCHEMA+'_append_seal',required=('append_transaction/audit.json',))
            require(extra['report_complete_sha256']==sha(directory/spec['marker']),'Ablation append marker refers to another report')
            proof.validate_append(verifier,directory/'report.md',directory/'append_transaction',spec['append_anchor'],recipe['canonical_root'])
        elif key=='fusion':
            tables[key]=validate_fusion(obj);extra=read(directory.parent/'APPENDED.json')
            require('schema' not in extra and extra['status']=='PASS' and extra['anchor']==spec['append_anchor'] and
                extra['report_complete_sha256']==sha(directory/spec['marker']) and extra['append_audit_sha256']==sha(directory.parent/'append_transaction/audit.json'),'Fusion append marker identity differs')
            verifier.pin(str(directory.parent/'APPENDED.json'),sha(directory.parent/'APPENDED.json'),directory)
            proof.validate_append(verifier,directory/'report.md',directory.parent/'append_transaction',spec['append_anchor'],recipe['canonical_root'])
    require(set(details)=={'core','mtl','prior','sft','empty','fusion'} and not RAW_ATTEMPTS,'Not all declared reports were verified without raw opens')
    return details,values,tables,verifier


def number(x):return 'NA (原统计量退化)' if x is None else f'{x:.6f}'


def render(result):
    lines=['# 用户模拟器与候选重排：原六范围及全部四组扩展','',
      '原六范围科学状态：**'+result['original_scientific_status']+'**；扩展覆盖：四组全部完成；整合科学状态：**'+result['status']+'**。执行 PASS 不改变原报告中的科学 PARTIAL。','',
      '主 story 是给定用户可见历史与候选内容的条件行为/评分概率模拟；副 story 是固定召回池内的重排。下面数值只转写封存汇总，没有重评分、拟合或根据测试结果选取方法/检查点。每组完整统计与限制见原正式报告。','',
      '| 组 | Story | 必需范围 | 正式报告 |','|---|---|---|---|']
    mapping={'core':('原六范围','原六范围完整声明'), 'mtl':('主线','MMoE/PLE，两域 full 与 matched 分列'),
        'prior':('主线','train-only alpha1 任务先验，两域 full 与 matched'), 'sft':('副线','五召回器×三域×A/C 全30池'),
        'empty':('主线消融','两固定权重×七域，每权重31695题'), 'fusion':('副线','TIGER author SID-group 全六池，验证集选alpha')}
    for key,d in result['components'].items():lines.append('| '+' | '.join([key,*mapping[key],'[报告]('+str(Path(d['directory'])/'report.md')+')'])+' |')
    for key,title in [('mtl','MMoE / PLE'),('prior','仅训练集任务先验')]:
        lines+=['','## '+title,'','| 分母 | 域 | 模型 | N | Acc | Task-equal Macro-F1 | NLL | Brier(sum) |','|---|---|---|---:|---:|---:|---:|---:|']
        for r in result['tables'][key]:
            m=r['metrics'];lines.append('| '+' | '.join([r['scope'],r['domain'],r['model'],str(r['n_questions']),*[number(m[x]) for x in ('accuracy','task_mean_macro_f1','nll','brier_multiclass_sum')]])+' |')
    for key,title,fields in [('sft','30 个实际商品候选池',['retriever','domain','variant','model']),('fusion','TIGER SID-group 融合',['domain','variant','model','alpha'])]:
        lines+=['','## '+title,'','| '+' | '.join([*fields,'N','R@1','R@5','R@10','N@5','N@10','MRR@10'])+' |',
            '| '+' | '.join(['---']*len(fields)+['---:']*7)+' |']
        keys=RANK_KEYS if key=='sft' else (*RANK_KEYS[:-1],'mrr_at_10')
        for r in result['tables'][key]:lines.append('| '+' | '.join([*[str(r[k]) for k in fields],str(r['n_questions']),*[number(r['metrics'][k]) for k in keys]])+' |')
    lines+=['','## 空历史消融：相同权重，不同输入','', '| 输入/权重 | 域 | N | Acc | Task-equal Macro-F1 | NLL | Brier(sum) |','|---|---|---:|---:|---:|---:|---:|']
    for key,entry in result['tables']['empty'].items():
        for domain,m in entry['metrics']['domains'].items():lines.append('| '+' | '.join([key,domain,str(m['n_questions']),*[number(m[x]) for x in ('accuracy','task_mean_macro_f1','nll','brier_multiclass_sum')]])+' |')
    lines+=['','完整逐任务/逐类、校准、期望 Pearson/Spearman、全部已定配对区间原样保存在 results.json 的 component_aggregates 及对应正式报告；本消费者不重新计算区间，不由点估计声称显著。',
      '', '科学边界：源内 full KuaiSAR196165题、matched20000题和 MovieLens10000题分母分开；MovieLens原十档均衡，不是人口自然评分分布。多任务架构只用训练集词表/固定预算及验证集选轮，MovieLens单任务退化不能说明跨任务迁移，也不构成七域 zero-shot。先验固定 Laplace alpha1，仅train标签拟合；它不是个体历史建模。',
      '', 'SFT补测155410次跨池/输入推理对应15541个独立author查询，A/C及五候选池不能相加成独立事件。actual-item与TIGER SID-group不能跨单位相减；Top10重排不能改变R@10。SFT到joint RL4差异还包含额外推荐数据和训练预算；matched CE另行约束，不将历史tiltsoft目标误写为GRPO。',
      '', '空历史清空可见交互，保留目标/问题/选项/非历史上下文；Full与Empty不是字节相同输入，不等于分别训练的target-only模型，也不证明个体因果机制。融合即便C提示不显示排名，仍显式使用TIGER先验；不能称rank-blind。alpha仅各验证池选择，固定test不拟合。',
      '', 'MIND4000为完整主口径，已知公开训练事件排除3999只是原固定诊断，不能声称完全无污染。公开模型暴露未知/MCQ迁移、UM父模型只在UM骨干内匹配、历史测试已被查看、可见token预算与512行为编码器容量差异等原限制继续保留。Brier为多类sum形式范围0–2；MAE不是proper score。用户簇bootstrap为逐点区间，未校正多重比较，也不含训练种子方差。',
      '', '原六范围与旧30NA历史报告不改写。MTL/prior/SFT正式报告按固定锚点分别追加；空历史和融合既有追加只校验，不重复追加。实际事务凭据见 APPEND_REGISTRY.json 与 COMPLETE.json；此正文不替代追加凭据。','']
    return '\n'.join(lines)


def finalize(out,append=False):
    with raw_guard():
        recipe,state=terminal(out)
        if state['status']!='READY':return state
        out=Path(out).resolve();details,values,tables,verifier=deep_components(recipe)
        scientific=values['core']['status']
        result=dict(schema=SCHEMA,status=scientific,original_scientific_status=scientific,extension_coverage_status='PASS',extension_groups=sorted(EXTENSION_KEYS),
            components=details,tables=tables,component_aggregates={k:v for k,v in values.items() if k!='core'},source_sha256=source_identity(),recipe_sha256=sha(out/'recipe.json'),
            original_six_scopes_unchanged=True,all_declared_cohorts_required=True,no_metric_CI_recomputation=True,no_test_selection=True,
            evidence_sha256=verifier.verified,inherited_transitive_raw_evidence=verifier.inherited)
        stable(out/'results.json',result);text=render(result)
        if (out/'report.md').exists():require((out/'report.md').read_text()==text,'Immutable extension report changed')
        else:(out/'report.md').write_text(text)
        if not append:
            review=dict(schema=SCHEMA+'_review',status='REVIEW_READY',scientific_status=scientific,
                files_sha256={n:sha(out/n) for n in ('results.json','report.md')},canonical_append_performed=False)
            stable(out/'REVIEW_READY.json',review);return review
        transactions={}
        for key,(anchor,title) in APPENDS.items():
            directory=Path(details[key]['directory']);report=directory/'report.md'
            evidence={str(directory/n):sha(directory/n) for n in ('report.md','COMPLETE.json')}
            evidence[str(out/'recipe.json')]=sha(out/'recipe.json')
            transaction=out/'component_append_transactions'/key
            append_report(report,anchor,title,evidence,transaction,root=recipe['canonical_root'],allowed_base=recipe['base'])
            transactions[key]=proof.validate_append(verifier,report,transaction,anchor,recipe['canonical_root'])
        evidence={str(out/n):sha(out/n) for n in ('recipe.json','PREPARED.json','results.json','report.md')}
        evidence.update({d['marker']:d['marker_sha256'] for d in details.values()})
        append_report(out/'report.md',ANCHOR,'用户模拟器与候选重排：全部既定扩展',evidence,out/'append_transaction',root=recipe['canonical_root'],allowed_base=recipe['base'])
        transactions['unified']=proof.validate_append(verifier,out/'report.md',out/'append_transaction',ANCHOR,recipe['canonical_root'])
        stable(out/'APPEND_REGISTRY.json',dict(schema=SCHEMA+'_append_registry',status='PASS',new_transactions=transactions,
            already_appended_and_verified=['core','empty','fusion'],no_duplicate_append=True))
        marker=dict(schema=SCHEMA,status=scientific,original_scientific_status=scientific,extension_coverage_status='PASS',n_extension_groups=4,
            recipe_sha256=sha(out/'recipe.json'),appended_to_exp_res=True,all_declared_cohorts_present=True,
            files_sha256={n:sha(out/n) for n in ('recipe.json','PREPARED.json','results.json','report.md','APPEND_REGISTRY.json','append_transaction/audit.json')},
            evidence_sha256={**evidence,**{str(out/'component_append_transactions'/k/'audit.json'):sha(out/'component_append_transactions'/k/'audit.json') for k in APPENDS}},
            raw_open_attempts=RAW_ATTEMPTS)
        stable(out/'COMPLETE.json',marker);return marker


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=('prepare','status','finalize','watch'))
    p.add_argument('--base',type=Path,default=BASE);p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--prior-report-dir',type=Path);p.add_argument('--fusion-root',type=Path);p.add_argument('--append',action='store_true');p.add_argument('--poll-seconds',type=float,default=30)
    a=p.parse_args(argv);require(0<a.poll_seconds<=30,'Poll interval must be in (0,30]')
    if a.mode=='prepare':
        require(a.prior_report_dir is not None and a.fusion_root is not None,'Explicit required prior report and fusion recovery root must be supplied')
        with raw_guard():prepare(a.base,a.prior_report_dir,a.fusion_root,a.out)
        print('PREPARED');return 0
    with (a.out/'consumer.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            try:
                with raw_guard():result=terminal(a.out)[1] if a.mode=='status' else finalize(a.out,a.append)
            except Exception as exc:
                atomic(a.out/'ERROR.json',dict(schema=SCHEMA+'_error',status='FAIL',type=type(exc).__name__,message=str(exc)));raise
            print(__import__('json').dumps({k:result[k] for k in ('status','waiting_for','needs_recovery','original_scientific_status') if k in result}),flush=True)
            if a.mode!='watch' or result['status']!='WAITING':return 1 if result['status']=='NEEDS_RECOVERY' else 0
            time.sleep(a.poll_seconds)


if __name__=='__main__':raise SystemExit(main())
