#!/usr/bin/env python3
"""Register the complete same-pool SFT supplement behind the CE4 priority gate."""
from __future__ import annotations
import argparse
from pathlib import Path
import sys
import json

import cross_retriever_sft_common as c
import run_campaign_v2 as scheduler

PYTHON=c.BASE/'envs/response/bin/python'
OWN=Path(__file__).resolve()
EXECUTION=c.BASE/'runs/campaign/cross_retriever_sft_execution_20261023'
CE_EXECUTION=c.BASE/'runs/campaign/joint_ce_control_execution_v4'
CE_REPORT=c.BASE/'runs/joint_ce_control/report'
CE_REPORT_EXECUTION=c.BASE/'runs/joint_ce_control/final_report_execution'
CE_PLAN=c.BASE/'runs/campaign/joint_ce_control_plan_v4.json'
PRIORITY_FILES=(CE_EXECUTION/'COMPLETE.json',CE_REPORT/'COMPLETE.json',CE_REPORT_EXECUTION/'COMPLETE.json',CE_EXECUTION/'status.json')


def make_plan(recipe,plan_path=c.PLAN):
    out=Path(recipe['out']);worker=c.ROOT/'scripts/baselines/cross_retriever_sft.py';stages=[]
    def add(key,mode,resource,dependencies,ready,complete,extra=()):
        script=worker if mode in ('infer','score') else OWN
        argv=[str(PYTHON),'-B',str(script),mode,'--plan',str(plan_path),*map(str,extra)]
        stages.append(dict(key=key,argv=argv,resource=resource,workdir=str(c.ROOT),dependencies=dependencies,
            ready_files=list(map(str,ready)),complete_files=list(map(str,complete)),retry_exit_codes=[],max_retries=0))
    add('ce4_priority','gate','cpu',[],PRIORITY_FILES,[out/'priority/COMPLETE.json'])
    add('verify_native_inputs','verify-inputs','cpu',['ce4_priority'],[out/'priority/COMPLETE.json'],[out/'input_audit/COMPLETE.json'])
    for spec in recipe['cohorts']:
        key=spec['key'];evaluation=out/'evaluations'/key
        add('infer_'+key,'infer','gpu',['verify_native_inputs'],[out/'input_audit/COMPLETE.json',Path(spec['native'])/'COMPLETE'],[evaluation/'COMPLETE'],['--cohort',key,'--resume'])
        add('score_'+key,'score','cpu',['infer_'+key],[evaluation/'COMPLETE'],[out/'metrics'/key/'COMPLETE'],['--cohort',key])
    add('report','report','cpu',['score_'+s['key'] for s in recipe['cohorts']],[],[out/'report/COMPLETE.json'])
    plan=dict(schema=scheduler.SCHEMA,source_root=str(c.ROOT),gpu_ids=[0,3,6,7],supplement_root=str(out),source_sha256=recipe['source_sha256'],
        protocol=dict(scope=c.SCHEMA,all30_cohorts=True,n_cohort_questions=155410,n_author_queries=15541,training=False,prompt_or_tokenizer_rebuilt=False,
            policy='sft4375',single_gpu_worker=True,shared_gpu_flock_and_fresh_idle_probe='run_campaign_v2',resamples=2000,seed=42,
            priority='CE4 execution terminal and complete scientific report + final report execution; no result-dependent model selection'),stages=stages)
    scheduler.validate_plan(plan);return plan


def make_recipe(out=c.OUT):
    return dict(schema=c.SCHEMA+'_recipe',out=str(Path(out).resolve()),policy='sft4375',cohorts=c.metadata_cohorts(),model=c.metadata_model_proof(),
        source_sha256=c.source_identity(),n_cohort_questions=155410,n_author_queries=15541,resamples=2000,seed=42,
        single_physical_gpu_per_worker=True,micro_max_rows=12,micro_max_tokens=32768,
        source_input_policy='Original sealed six-file caches, original IDs/order/history/options; no rendering, truncation, filtering, GT injection or regrouping',
        comparison='Raw retriever, same-pool frozen SFT4375, same-pool old genuine jointRL4 finalepoch4; no separate-domain RL substituted',
        legacy_CI_note='Old reports/intervals remain unchanged; this separate three-way comparison fixes2000 whole-user resamples seed42',
        old_NA_reports_unchanged=True,canonical_append_requested=False,priority_files=list(map(str,PRIORITY_FILES)),
        allowed_gpu_ids=[0,3,6,7],test_model_or_arm_selection='none; every declared30 cohort is required')


def prepare(out=c.OUT,plan_path=c.PLAN):
    out=Path(out).resolve();plan_path=Path(plan_path).resolve()
    c.require(out==c.OUT and plan_path==c.PLAN,'Use the independent data3 supplement namespace')
    recipe=make_recipe(out)
    plan=make_plan(recipe,plan_path);c.stable(out/'recipe.json',recipe);c.stable(plan_path,plan)
    c.stable(out/'PREPARED.json',dict(schema=c.SCHEMA+'_prepared',status='PASS',recipe_sha256=c.sha(out/'recipe.json'),plan_sha256=c.sha(plan_path),
        n_cohorts=30,n_gpu_stages=30,n_stages=63,source_sha256=recipe['source_sha256'],gpu_started=False))
    c.verify_recipe(plan_path);return dict(status='PASS',n_cohorts=30,n_stages=len(plan['stages']),gpu_started=False)


def priority_proof(paths=PRIORITY_FILES):
    execution,report,report_execution,state=map(c.read,paths)
    c.require(execution['schema']==scheduler.STATE_SCHEMA and execution['status']=='PASS' and execution['status_sha256']==c.sha(paths[3]) and
        state['schema']==scheduler.STATE_SCHEMA and execution['plan_sha256']==state['plan_sha256']==c.sha(CE_PLAN) and
        len(state['stages'])==272 and all(s['status']=='PASS' for s in state['stages'].values()),
        'CE4 must be genuinely complete with all272 stages successful')
    c.require(report['schema']=='matched_joint_ce_four_epoch_report_v1' and report['status'] in ('PASS','PARTIAL'),'CE4 scientific report is incomplete')
    c.require(report_execution['schema']=='matched_ce_final_report_execution_v1' and report_execution['status']=='PASS' and
        report_execution['scientific_report_status']==report['status'] and report['appended_to_exp_res'] is True,'CE4 final scientific status was not preserved')
    evidence={str(p):c.sha(p) for p in (*paths,CE_PLAN)}
    for directory,marker in ((Path(paths[1]).parent,report),(Path(paths[2]).parent,report_execution)):
        for name,h in marker['files_sha256'].items():
            p=(directory/name).resolve();c.require(p.is_relative_to(directory) and c.sha(p)==h,'CE4 scientific terminal payload changed')
            evidence[str(p)]=h
    payload=c.read(Path(paths[2]).parent/'report_execution.json')
    c.require(payload['status']=='PASS' and payload['scientific_report_status']==report['status'] and payload['scientific_partial_status_preserved'] is True and
        payload['report_complete']==dict(path=str(paths[1]),sha256=c.sha(paths[1])),'CE4 final execution is not bound to its actual scientific report')
    return dict(schema=c.SCHEMA+'_priority',status='PASS',CE4_scientific_status=report['status'],CE4_execution_status=execution['status'],
        no_gpu_job_started=True,evidence_sha256=evidence)


def gate(plan_path):
    recipe,_=c.verify_recipe(plan_path);proof=priority_proof();c.stable(Path(recipe['out'])/'priority/COMPLETE.json',proof);return proof


def verify_inputs(plan_path):
    recipe,_=c.verify_recipe(plan_path)
    from cross_retriever_sft import require_priority
    require_priority(recipe)
    state,guard=c.gt_guard();sys.addaudithook(guard);items=[]
    for spec in recipe['cohorts']:
        data=c.strict_dataset(spec)
        items.append(dict(key=spec['key'],n_questions=len(data),n_users=len({str(r['user_id']) for r in data.rows}),
            UID_order_sha256=c.jhash([r['sample_id'] for r in data.rows]),original_input_ids_hashes_sha256=c.jhash([r['input_ids_sha256'] for r in data.rows]),
            n_native_tokens=len(data.tokens),native_manifest_sha256=spec['native_manifest_sha256'],native_complete_sha256=spec['native_complete_sha256'],
            full_six_file_and_per_row_u4le_checks=True,no_tokenizer_no_prompt_render=True))
        c.require(items[-1]['n_users']==spec['n_users'],'Native user denominator changed')
    c.require(len(items)==30 and sum(x['n_questions'] for x in items)==155410 and not state['blocked'],'Input audit not complete')
    out=Path(recipe['out'])/'input_audit';payload=dict(schema=c.SCHEMA+'_input_audit',status='PASS',cohorts=items,labels_read=False,weights_read=False,
        original_UID_history_options_tokens_preserved=True,source_sha256=c.source_identity(),plan_sha256=c.sha(plan_path))
    c.stable(out/'audit.json',payload);c.stable(out/'COMPLETE.json',dict(schema=payload['schema'],status='PASS',n_cohorts=30,n_questions=155410,
        files_sha256={'audit.json':c.sha(out/'audit.json')},plan_sha256=c.sha(plan_path)))
    return dict(status='PASS',n_cohorts=30,n_questions=155410)


def report(plan_path):
    recipe,_=c.verify_recipe(plan_path);out=Path(recipe['out'])/'report';entries=[];evidence={str(plan_path):c.sha(plan_path)}
    for spec in recipe['cohorts']:
        directory=Path(recipe['out'])/'metrics'/spec['key'];seal=c.read(directory/'COMPLETE');metric=c.read(directory/'metrics.json')
        c.require(seal['status']==metric['status']=='PASS' and seal['schema']==metric['schema']==c.SCHEMA+'_same_pool_metrics' and
            metric['cohort']==spec and metric['n_questions']==spec['n_questions'] and metric['n_users']==spec['n_users'] and
            metric['top10_recall_invariant'] is True and set(metric['models'])=={'retriever','sft4375','joint_rl4'} and
            set(metric['contrasts'])=={'sft4375_minus_retriever','joint_rl4_minus_retriever','joint_rl4_minus_sft4375'},'Missing or partial fixed comparison')
        c.require(all(ci['resamples']==2000 and ci['seed']==42 and ci['n_users']==spec['n_users'] and
            set(ci['intervals'])=={'recall_at_1','recall_at_5','recall_at_10','ndcg_at_5','ndcg_at_10','mrr_at_pool'} for ci in metric['contrasts'].values()),
            'Comparison changed the fixed whole-user bootstrap or metric coverage')
        for name,h in seal['files_sha256'].items():c.require(c.sha(directory/name)==h,'Changed sealed score output')
        for name,h in seal['evidence_sha256'].items():c.require(c.sha(name)==h,'Changed comparison evidence')
        evidence[str(directory/'COMPLETE')]=c.sha(directory/'COMPLETE');evidence[str(directory/'metrics.json')]=c.sha(directory/'metrics.json')
        entries.append(metric)
    c.require(len(entries)==30 and sum(e['n_questions'] for e in entries)==155410,'The full supplement cannot omit a failed cohort')
    result=dict(schema=c.SCHEMA+'_report',status='PASS',n_cohorts=30,n_cohort_questions=155410,n_author_queries=15541,entries=entries,
        all_original_30_cohorts_required=True,old_reports_and_CI_unchanged=True,canonical_append_performed=False,source_sha256=c.source_identity(),evidence_sha256=evidence)
    lines=['原候选池上的 SFT4375 补充对照。','',
      '全部 30 个固定 test cohort：五个召回器 × 三域 × A/C。每个召回器 31,082 次推理，共 155,410 次；底层独立 author 查询仍为 15,541 条，A/C 与不同候选池不构成新增独立用户事件。每域题数 Industrial4,533、Games6,142、Office4,866；保持官方全量测试分母，GT 不在候选中也保留。','',
      '复用原六文件缓存，原生 token IDs、UID、历史、十候选及其排列均未重建。只使用固定 SFT4375，与同池原 joint RL4 最终 epoch4 和原始召回排序比较；未使用旧分域 RL 冒充 joint。A 显示召回排名、C 不显示排名，全部如实呈现。','',
      '下面全部指标为实际 catalog item 精确命中，不与 TIGER author SID-group panel 混比。Top10 pool 不变，因此 R@10 必须不变。概率是十个选项一次联合前向的 T=1 softmax，无融合、校准、GT 补入或 seen-item 过滤。','',
      '三方各六指标及全部配对区间详见 comparison.json。新比较按 cohort 分别使用 2,000 次 whole-user、query-weighted bootstrap，seed42，区间为逐项95%而非多重校正，不包含训练随机种子方差。旧 seed20261021 等历史区间保持原位，没有改写。','',
      '此对照衡量固定 SFT 到 Amazon TIGER 课程联合 RL 后的变化，同时包含额外推荐任务数据和训练预算，不能单独归因于 RL 损失；匹配 CE 控制另行报告。既有测试此前已用于其他实验，不能称作全流程从未查看的新 holdout；本补充没有依据测试结果选 checkpoint、候选池或 A/C。','',
      '| 召回器 | 域 | 输入 | N | 模型 | R@1 | R@5 | R@10 | N@5 | N@10 | MRR@10 |','|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|']
    for entry in entries:
        s=entry['cohort']
        for name,values in entry['models'].items():lines.append('| '+' | '.join([s['retriever'],s['domain'],s['variant'],str(entry['n_questions']),name,*[f'{values[k]:.8f}' for k in ('recall_at_1','recall_at_5','recall_at_10','ndcg_at_5','ndcg_at_10','mrr_at_pool')]])+' |')
    lines+=['','旧 30 项 NA 是当时未测的历史事实，原报告没有改写。本独立补充在所有 cohort 真实封存后报告；未将失败项或缺行改成零分、uniform 或有选择的 NA。','']
    c.stable(out/'comparison.json',result);c.stable(out/'report.md','\n'.join(lines))
    c.stable(out/'COMPLETE.json',dict(schema=result['schema'],status='PASS',n_cohorts=30,n_cohort_questions=155410,n_author_queries=15541,
        canonical_append_performed=False,files_sha256={n:c.sha(out/n) for n in ('comparison.json','report.md')},evidence_sha256=evidence))
    return dict(status='PASS',n_cohorts=30,n_cohort_questions=155410,canonical_append_performed=False)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('mode',choices=['prepare','gate','verify-inputs','report']);parser.add_argument('--plan',type=Path,default=c.PLAN);args=parser.parse_args(argv)
    result=prepare(plan_path=args.plan) if args.mode=='prepare' else {'gate':gate,'verify-inputs':verify_inputs,'report':report}[args.mode](args.plan)
    print(json.dumps(result))


if __name__=='__main__':main()
