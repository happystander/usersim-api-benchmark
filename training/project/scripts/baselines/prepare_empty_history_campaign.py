#!/usr/bin/env python3
"""Register the fixed empty-history supplement and resource-priority gate.

No task is launched by prepare. CPU compilation may precede CE completion;
every GPU inference requires the existing CE4 campaign and report to finish.
The combined report waits for the original six-scope scientific report too.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import empty_history_common as c
import run_campaign_v2 as scheduler

OWN=Path(__file__).resolve();PYTHON=c.BASE/'envs/response/bin/python'
PLAN=c.BASE/'runs/campaign/empty_history_ood_plan.json'
EXECUTION=c.BASE/'runs/campaign/empty_history_ood_execution'
CE_PLAN=c.BASE/'runs/campaign/joint_ce_control_plan_v4.json'
CE_PLAN_SHA='438302a18c9df8d854bff5f133a0bb7d8f420105684c909b45fd1b41d43d01c0'
CE_EXECUTION=c.BASE/'runs/campaign/joint_ce_control_execution_v4'
CE_ROOT=c.BASE/'runs/joint_ce_control'
SCIENTIFIC=c.BASE/'runs/scientific_results_v2'
ANCHOR='usersim-two-policy-empty-history-ood-20261023'


def payload_files(directory,marker,schemas,statuses=('PASS',)):
 directory=Path(directory);seal=c.read(directory/marker)
 c.require(seal.get('schema') in schemas and seal.get('status') in statuses,'Unknown/failed prerequisite seal')
 c.require(isinstance(seal.get('files_sha256'),dict) and seal['files_sha256'],'Prerequisite seal lacks payload pins')
 for name,expected in seal['files_sha256'].items():
  p=(directory/name).resolve();c.require(p.is_relative_to(directory.resolve()) and isinstance(expected,str) and c.sha(p)==expected,'Changed prerequisite payload: '+str(p))
 return seal


def priority_gate(out=c.OUT/'priority',*,ce_plan=CE_PLAN,ce_execution=CE_EXECUTION,ce_root=CE_ROOT):
 plan=c.read(ce_plan);controller=c.read(Path(ce_execution)/'COMPLETE.json');status=c.read(Path(ce_execution)/'status.json')
 c.require(controller.get('schema')==scheduler.STATE_SCHEMA and controller.get('status')=='PASS' and controller['plan_sha256']==c.sha(ce_plan) and
  controller['status_sha256']==c.sha(Path(ce_execution)/'status.json') and status['plan_sha256']==controller['plan_sha256'] and
  controller['counts']=={'PASS':272} and len(plan['stages'])==272 and len(status['stages'])==272 and
  set(status['stages'])=={s['key'] for s in plan['stages']} and all(x['status']=='PASS' for x in status['stages'].values()),'CE4 queue is not fully finished; empty-history GPU jobs stay gated')
 evidence={str(Path(ce_execution)/'COMPLETE.json'):c.sha(Path(ce_execution)/'COMPLETE.json'),str(ce_plan):c.sha(ce_plan)}
 for stage in plan['stages']:
  path=Path(ce_execution)/'stages'/stage['key']/'COMPLETE.json';marker=c.read(path)
  c.require(marker['status']=='PASS' and marker['key']==stage['key'] and marker['plan_sha256']==controller['plan_sha256'] and marker['stage_sha256']==scheduler.json_hash(stage),'CE priority stage completion identity changed')
  # Inference results/weights need not be re-opened for a resource gate.
  evidence[str(path)]=c.sha(path)
 execution=payload_files(Path(ce_root)/'final_report_execution','COMPLETE.json',{'matched_ce_final_report_execution_v1'})
 report=payload_files(Path(ce_root)/'report','COMPLETE.json',{'matched_joint_ce_four_epoch_report_v1'},('PASS','PARTIAL'))
 detail=c.read(Path(ce_root)/'final_report_execution/report_execution.json')
 c.require(detail['scientific_partial_status_preserved'] is True and detail['scientific_report_status']==report['status']==execution['scientific_report_status'] and
  Path(detail['report_complete']['path']).resolve()==(Path(ce_root)/'report/COMPLETE.json').resolve() and
  detail['report_complete']['sha256']==c.sha(Path(ce_root)/'report/COMPLETE.json'),'CE execution PASS cannot replace scientific PARTIAL')
 for p in (Path(ce_root)/'final_report_execution/COMPLETE.json',Path(ce_root)/'report/COMPLETE.json'):evidence[str(p)]=c.sha(p)
 c.stable(Path(out)/'COMPLETE.json',dict(schema=c.SCHEMA+'_resource_priority',status='PASS',ce_all272_stages_terminal_pass=True,
  scientific_ce_status_preserved=report['status'],selection='Resource ordering only, never model metric values',evidence_sha256=evidence))
 return c.read(Path(out)/'COMPLETE.json')


def stage(key,resource,argv,dependencies,ready,complete):
 return dict(key=key,resource=resource,argv=[str(x) for x in argv],workdir=str(c.ROOT),dependencies=dependencies,
  ready_files=[str(x) for x in ready],complete_files=[str(x) for x in complete],max_retries=0,
  env={'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2','TOKENIZERS_PARALLELISM':'false','PYTHONDONTWRITEBYTECODE':'1'})


def plan_for(out=c.OUT):
 out=Path(out).resolve();data=out/'data';compiled=out/'native';script=c.ROOT/'scripts/baselines'
 stages=[stage('compile_empty_inputs','cpu',[PYTHON,'-B',script/'compile_empty_history_usersim.py','build','--data',data,'--out',compiled],[],[c.READY,c.TOKENIZER],[compiled/'ABLATION_COMPLETE.json']),
  stage('ce4_resource_priority','cpu',[PYTHON,'-B',OWN,'verify-priority','--out',out],[],[CE_EXECUTION/'COMPLETE.json',CE_ROOT/'final_report_execution/COMPLETE.json',CE_ROOT/'report/COMPLETE.json'],[out/'priority/COMPLETE.json'])]
 keys=[]
 for policy in c.POLICIES:
  for i in range(4):
   key=f'{policy}_empty_shard{i}';keys.append(key);directory=out/'predictions'/policy/f'shard{i}'
   s=stage(key,'gpu',[PYTHON,'-B',script/'empty_history_decider_adapter.py','--compiled',compiled,'--shard-index',i,'--policy',policy,'--out',directory],
    ['compile_empty_inputs','ce4_resource_priority'],[compiled/'ABLATION_COMPLETE.json',out/'priority/COMPLETE.json'],[directory/'COMPLETE'])
   s['resume_flag']='--resume';s['resume_files']=[str(directory/'run_config.json')];stages.append(s)
 stages.append(stage('score_fixed_all_arms','cpu',[PYTHON,'-B',script/'score_empty_history_usersim.py','--data',data,'--compiled',compiled,'--prediction-root',out/'predictions','--out',out/'statistics'],keys,
  [out/'predictions'/p/f'shard{i}'/'COMPLETE' for p in c.POLICIES for i in range(4)],[out/'statistics/COMPLETE.json']))
 stages.append(stage('combined_scientific_report','cpu',[PYTHON,'-B',OWN,'report','--out',out,'--append'],['score_fixed_all_arms'],
  [SCIENTIFIC/'COMPLETE.json'],[out/'report/COMPLETE.json',out/'report/APPEND_COMPLETE.json']))
 result=dict(schema=scheduler.SCHEMA,gpu_ids=list(scheduler.GPUS),source_root=str(c.ROOT),source_sha256=c.sources(),stages=stages,
  protocol=dict(schema=c.SCHEMA,policies=list(c.POLICIES),rows_per_policy=c.N,condition='empty_visible_history',full_history_reference='same fixed SFT4375/jointRL4 only',
  temperature=1.0,max_length=8192,seed=c.SEED,resamples=c.RESAMPLES,resource_priority='all existing CE4 compute and report before new GPU work',boundaries=list(c.BOUNDARIES)))
 scheduler.validate_plan(result);return result


def prepare(out=c.OUT,plan_path=PLAN):
 out,plan_path=Path(out).resolve(),Path(plan_path).resolve()
 c.require(out.is_relative_to(c.BASE) and plan_path.is_relative_to(c.BASE),'All supplement products must remain on data3')
 plan=plan_for(out);ready=c.read(c.READY)
 c.require(ready['rows']==c.N and ready['domains']==c.COUNTS and ready['inputs']['sha256']==c.INPUT_SHA and c.sha(c.TOKENIZER)==c.TOKENIZER_SHA,'Original fixed OOD cohort/tokenizer changed')
 ce_plan=c.read(CE_PLAN);c.require(c.sha(CE_PLAN)==CE_PLAN_SHA and len(ce_plan['stages'])==272,'CE4 priority scope changed')
 refs={}
 for policy in c.POLICIES:
  directory=c.BASE/'runs/reference_models'/policy
  cfg=c.read(directory/'run_config.json');c.require(cfg['model']==policy and cfg['rows']==c.N and cfg['inputs_sha256']==ready['inputs']['sha256'],'Wrong existing full-history model/cohort')
  c.require(c.sha(directory/'run_config.json')==c.FULL_REF_PINS[policy]['run_config.json'],'Fixed full-history configuration changed')
  refs[policy]={str(directory/n):c.sha(directory/n) for n in ('run_config.json','COMPLETE','PREDICTIONS_COMPLETE')}
 recipe=dict(schema=c.SCHEMA+'_recipe',out=str(out),plan_path=str(plan_path),source_sha256=c.sources(),input_ready_sha256=c.sha(c.READY),
  original_input_sha256=ready['inputs']['sha256'],original_labels_sha256_inherited_only=ready['labels']['sha256'],tokenizer_sha256=c.sha(c.TOKENIZER),
  policies=[c.fixed_model(p) for p in c.POLICIES],full_history_references=refs,
  fixed_contrasts=[p+'_empty minus '+p+'_full' for p in c.POLICIES],seed=c.SEED,resamples=c.RESAMPLES,max_length=8192,rows_per_policy=c.N,
  intervention='Only visible historical interactions removed. No wrong-user/source/base/retraining arms.',
  ce_priority_plan=dict(path=str(CE_PLAN),sha256=c.sha(CE_PLAN)),original_scientific_report=str(SCIENTIFIC/'COMPLETE.json'),boundaries=list(c.BOUNDARIES))
 c.stable(out/'recipe.json',recipe);c.stable(plan_path,plan)
 c.stable(out/'PREPARED.json',dict(schema=c.SCHEMA+'_prepared',status='PASS',recipe_sha256=c.sha(out/'recipe.json'),plan_sha256=c.sha(plan_path),source_sha256=c.sources(),no_gpu_started=True,labels_opened=False))
 return recipe


def verify_recipe(out):
 out=Path(out);recipe=c.read(out/'recipe.json');seal=c.read(out/'PREPARED.json')
 c.require(recipe['schema']==c.SCHEMA+'_recipe' and seal['schema']==c.SCHEMA+'_prepared' and seal['status']=='PASS' and
  seal['recipe_sha256']==c.sha(out/'recipe.json') and seal['plan_sha256']==c.sha(recipe['plan_path']) and
  recipe['source_sha256']==seal['source_sha256']==c.sources() and recipe['out']==str(out.resolve()),'Empty-history preregistration/source changed')
 c.require(c.read(recipe['plan_path'])==plan_for(out),'Changed fixed supplement DAG')
 c.require(recipe['ce_priority_plan']=={'path':str(CE_PLAN),'sha256':CE_PLAN_SHA} and c.sha(CE_PLAN)==CE_PLAN_SHA,'Changed already registered CE4 priority plan')
 return recipe


def show(x):return 'NA' if x is None else f'{x:.5f}'
def interval(obj):return show(obj['delta_model_minus_reference'])+' ['+(', '.join(show(x) for x in obj['ci95_percentile']) if obj['ci95_percentile'] is not None else 'NA')+']'


def render(result,original_scientific,scientific_status):
 lines=['# 用户模拟器：固定权重的空历史输入消融','',
 '本补充与[原六范围完整数值报告]('+str(original_scientific)+')共同阅读；原报告的科学状态为 '+scientific_status+'，此补充不会升级其状态。',
 '两组权重分别保留全部31,695道相同题目。Full和Empty是不同输入条件，以固定UID/目标/问题/选项不变的桥配对；不是字节相同的上下文。只清空模型可见历史，不重新训练。','',
 '数值为原尺度；Acc/F1/ECE在0–1，multiclass-sum Brier在0–2，相关在−1–1，NLL及任务误差按原定义。Pearson/Spearman来自概率加权期望，不是argmax评分。','',
 '| 固定权重 / 输入 | 域 | N | Acc | 任务平均Macro-F1 | NLL | Brier |','|---|---|---:|---:|---:|---:|---:|']
 for key,entry in result['entries'].items():
  for domain,m in entry['metrics']['domains'].items():lines.append('| '+ ' | '.join([key,domain,str(m['n_questions']),*[show(m[x]) for x in ('accuracy','task_mean_macro_f1','nll','brier_multiclass_sum')]])+' |')
 lines+=['','| 固定权重 / 输入 | 任务 | N | Acc | Macro-F1 | 期望Pearson | 期望Spearman |','|---|---|---:|---:|---:|---:|---:|']
 for key,entry in result['entries'].items():
  for task,m in entry['metrics']['tasks'].items():lines.append('| '+' | '.join([key,task,str(m['n_questions']),*[show(m.get(x)) for x in ('accuracy','macro_f1','expected_pearson','expected_spearman')]])+' |')
 lines+=['','所有差值均为 Empty−同权重Full；固定1000次域内whole-user成对bootstrap、seed20261022，95%百分位区间。逐点区间未做多重比较校正；退化相关保留NA。','',
 '| 固定对比 | 域 | N | Acc差值 [CI] | 任务平均F1差值 [CI] |','|---|---|---:|---|---|']
 for key,groups in result['paired_response'].items():
  for domain,m in groups['domains'].items():lines.append('| '+' | '.join([key,domain,str(m['n_questions']),interval(m['accuracy']),interval(m['mean_task_macro_f1'])])+' |')
 lines+=['','| 固定对比 | 数值任务 | 任务N | 期望Pearson差值 [CI] |','|---|---|---:|---|']
 for key,groups in result['paired_response'].items():
  policy=key.split('_empty minus ')[0]
  for domain,m in groups['domains'].items():
   for task,ci in m['expected_pearson_by_task'].items():
    n=result['entries'][policy+'_empty']['metrics']['tasks'][domain+'__'+task]['n_questions']
    lines.append('| '+' | '.join([key,domain+'__'+task,str(n),interval(ci)])+' |')
 lines+=['','| 固定对比 | 域/任务 | 概率损失/任务误差 | N | Empty−Full [CI] |','|---|---|---|---:|---|']
 for key,groups in result['paired_probability'].items():
  for group,stats in groups.items():
   for metric,m in stats.items():lines.append('| '+' | '.join([key,group,metric,str(m['n_questions']),interval(m)])+' |')
 lines+=['','NLL/Brier/RPS越小越好；MAE不是proper score。概率损失与排序/决策指标各自报告，不用单一结果选取权重或输入条件。','',
 '科学边界：这只说明既定权重在空历史条件下的表现变化，不能单独证明个体化因果机制。原三评分域的长历史筛选不适用于全部四行为域；冻结可见历史也不等于原始全历史。原源采样更正（KuaiSAR任务内无GT UID哈希；MovieLens原十档各1000）保持有效，不能把均衡样本的校准当人口校准。MIND完整4000与原报告已知事件排除后的3999诊断不得混称；本补充按授权只做完整31695，不新增3999消融。UM父模型权重对照只在UM骨干内匹配，不与Decider同骨干；公开模型MCQ迁移、已知/未知曝光及历史测试检查限制仍成立。历史jointRL是detached KL-tilted soft-target CE+.001 forward KL；matched CE的同数据同预算对照作用由原报告保留，不把历史目标写成GRPO或.8期望+.2CE。','']
 return '\n'.join(lines)


def report(out=c.OUT,*,append=False):
 out=Path(out).resolve();verify_recipe(out)
 required=[out/'statistics/COMPLETE.json',SCIENTIFIC/'COMPLETE.json']
 missing=[str(p) for p in required if not p.exists()]
 if missing:
  result=dict(schema=c.SCHEMA+'_report_state',status='WAITING',waiting_for=missing)
  c.atomic(out/'report/STATUS.json',result);return result
 stats=payload_files(out/'statistics','COMPLETE.json',{'usersim_empty_history_same_policy_comparison_v1_seal'})
 original=payload_files(SCIENTIFIC,'COMPLETE.json',{'usersim_scientific_results_composition_v2_native_config_recovery'},('PASS','PARTIAL'))
 result=c.read(out/'statistics/comparison.json');c.require(result['status']=='PASS' and set(result['entries'])=={p+'_'+k for p in c.POLICIES for k in ('empty','full')},'Missing fixed ablation arm')
 for entry in result['entries'].values():c.require(entry['metrics']['n_questions']==c.N and {d:m['n_questions'] for d,m in entry['metrics']['domains'].items()}==c.COUNTS,'Report cannot drop a fixed cohort')
 scientific=original.get('scientific_status',original['status']);c.require(scientific in ('PASS','PARTIAL'),'Unknown original scientific state')
 directory=out/'report';directory.mkdir(parents=True,exist_ok=True);text=render(result,SCIENTIFIC/'report.md',scientific)
 p=directory/'report.md'
 if p.exists():c.require(p.read_text()==text,'Immutable empty-history report changed')
 else:p.write_text(text)
 evidence={str(x):c.sha(x) for x in [*required,out/'recipe.json',out/'PREPARED.json']}
 payload=dict(schema=c.SCHEMA+'_report',status='PASS',scientific_status=scientific,empty_history_scientific_status='PASS',original_six_scope_status_preserved=True,
  source_sha256=c.sources(),statistics_sha256=c.sha(out/'statistics/comparison.json'),original_report=str(SCIENTIFIC/'report.md'),evidence_sha256=evidence)
 c.stable(directory/'summary.json',payload)
 names=['report.md','summary.json']
 c.stable(directory/'COMPLETE.json',dict(schema=c.SCHEMA+'_report_seal',status='PASS',scientific_status=scientific,
  files_sha256={n:c.sha(directory/n) for n in names},evidence_sha256=evidence))
 if append:
  from append_external_report import append_report
  append_report(p,ANCHOR,'用户模拟器：两组固定权重的空历史消融',evidence,directory/'append_transaction',root=c.ROOT,allowed_base=c.BASE)
  c.stable(directory/'APPEND_COMPLETE.json',dict(schema=c.SCHEMA+'_append_seal',status='PASS',report_complete_sha256=c.sha(directory/'COMPLETE.json'),
   files_sha256={'append_transaction/audit.json':c.sha(directory/'append_transaction/audit.json')},evidence_sha256=evidence))
 return payload


def main(argv=None):
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=('prepare','verify-priority','report'));p.add_argument('--out',type=Path,default=c.OUT);p.add_argument('--plan',type=Path,default=PLAN);p.add_argument('--append',action='store_true');a=p.parse_args(argv)
 if a.mode=='prepare':result=prepare(a.out,a.plan)
 elif a.mode=='verify-priority':verify_recipe(a.out);result=priority_gate(a.out/'priority')
 else:result=report(a.out,append=a.append)
 print(json.dumps({'status':result.get('status','PREPARED')}))


if __name__=='__main__':main()
