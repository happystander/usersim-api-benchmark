#!/usr/bin/env python3
"""Seal the secondary reranker plan, or report its separately sealed metrics."""
from __future__ import annotations
import argparse
import csv
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

SPEC=importlib.util.spec_from_file_location('reranker_plan_core',Path(__file__).with_name('rerank_fixed_tiger.py'))
core=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(core)
read,sha,atomic,require=core.read,core.sha,core.atomic,core.require
OUT=core.BASE/'runs/reranker_controls'
PYTHON=core.BASE/'envs/response/bin/python'


def smoke_cohort(base):
    source=base/'inputs/amazon_industrial/validation/C'
    manifest,values=core.load_inputs(source);directory=base/'smoke/inputs'
    require(not directory.exists(),'Smoke cohort is immutable');directory.mkdir(parents=True)
    selected=sorted(values,key=lambda r:(-len(json.dumps(r['features'],ensure_ascii=False)),r['sample_id']))[:3]
    with (directory/'inputs.jsonl').open('w') as f:
        for row in selected:f.write(json.dumps(row,ensure_ascii=False)+'\n')
    manifest={**manifest,'n_questions':3,'production_result_eligible':False,
        'input_sha256':sha(directory/'inputs.jsonl'),'uids_sha256':core.digest([r['sample_id'] for r in selected]),
        'smoke_subset':'three largest serialized feature contexts from source validation Industrial C, tie by UID; GT never read',
        'parent_input_manifest_sha256':sha(source/'manifest.json')}
    atomic(directory/'manifest.json',manifest);atomic(directory/'COMPLETE',{'schema':core.SCHEMA,'status':'PASS',
        'manifest_sha256':sha(directory/'manifest.json'),'inputs_sha256':manifest['input_sha256']})
    return directory


def build(args):
    base=Path(args.out).resolve();require(base==OUT,'Use the registered secondary artifact directory')
    require(not (base/'plan.json').exists(),'Plan is immutable')
    smoke=smoke_cohort(base)
    for model in core.MODELS:
        output=base/'smoke/preflight'/(model+'.json');output.parent.mkdir(parents=True,exist_ok=True)
        subprocess.run([str(PYTHON),'-B',str(Path(core.__file__).resolve()),'preflight','--inputs',str(smoke),
            '--model',model,'--output',str(output)],check=True)
    stages=[];workdir=str(core.ROOT);infer=Path(core.__file__).resolve();scorer=infer.with_name('score_fixed_tiger_controls.py')
    def stage(key,resource,argv,deps,ready,complete):
        stages.append({'key':key,'resource':resource,'argv':[str(PYTHON),'-B',*map(str,argv)],'workdir':workdir,
            'dependencies':deps,'ready_files':ready,'complete_files':list(map(str,complete)),
            'env':{'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','TOKENIZERS_PARALLELISM':'false'},'max_retries':0})
    metric_keys=[]
    for model,spec in core.MODELS.items():
        smoke_out=base/'smoke'/model;pre=base/'smoke/preflight'/(model+'.json');smoke_key='smoke_'+model
        model_ready=Path(spec['local_dir'])/'DOWNLOAD_READY.json'
        gate=core.BASE/'runs/finalization/COMPLETE.json'
        stage(smoke_key,'gpu',[Path(__file__).resolve(),'gated-infer','--release-gate',gate,'--',
            'infer','--inputs',smoke,'--model',model,'--preflight',pre,
            '--out',smoke_out,'--device','cuda:0','--batch-pairs','4','--allow-smoke'],[],
            [str(smoke/'COMPLETE'),{'path':str(pre),'sha256':sha(pre)},
             {'path':str(model_ready),'sha256':sha(model_ready)},str(gate)],[smoke_out/'COMPLETE'])
        for domain in core.DOMAINS:
            for variant in ('A','C'):
                cohort=base/'inputs'/domain/'test'/variant;pre=base/'preflight'/model/domain/(variant+'.json')
                require(pre.exists(),'Full fixed test-cohort CPU preflight must finish before plan freeze')
                result=read(pre);require(result['status']=='PASS' and result['source_sha256']==sha(infer) and
                    result['n_questions']==core.COUNTS[domain]['test'] and result['truncated_pairs']==0,
                    'Full test preflight is invalid')
                output=base/'evaluations'/model/domain/variant;key='infer_'+model+'_'+domain+'_'+variant
                stage(key,'gpu',[infer,'infer','--inputs',cohort,'--model',model,'--preflight',pre,
                    '--out',output,'--device','cuda:0','--batch-pairs','4'],[smoke_key],
                    [{'path':str(cohort/'COMPLETE'),'sha256':sha(cohort/'COMPLETE')},
                     {'path':str(cohort/'inputs.jsonl'),'sha256':sha(cohort/'inputs.jsonl')},
                     {'path':str(pre),'sha256':sha(pre)}, {'path':str(model_ready),'sha256':sha(model_ready)}],
                    [output/'COMPLETE',output/'predictions.jsonl'])
                labels=core.ROOT/'runs/sidreasoner_tiger_decider_20261015/labels/test'/domain
                metric=base/'metrics'/model/domain/variant;metric_key='score_'+model+'_'+domain+'_'+variant;metric_keys.append(metric_key)
                stage(metric_key,'cpu',[scorer,'--inputs',cohort,'--evaluation',output,'--labels',labels,
                    '--out',metric,'--resamples','2000'],[key],
                    [str(labels/'COMPLETE')],[metric/'COMPLETE',metric/'metrics.json'])
    stage('report','cpu',[Path(__file__).resolve(),'report','--out',base],metric_keys,[],[base/'report/COMPLETE',base/'report/report.md'])
    appender=infer.with_name('append_external_report.py');parent_appender=core.ROOT/'scripts/append_mixed_experiment_report.py'
    stage('append_report','cpu',[Path(__file__).resolve(),'append','--out',base],['report'],
        [str(base/'report/COMPLETE')],[base/'report_append/COMPLETE.json'])
    runtime=[infer,scorer,Path(__file__).resolve(),appender,parent_appender]
    controller=core.ROOT/'scripts/baselines/run_campaign_v2.py'
    require(controller.exists(),'Wait for audited V2 campaign controller')
    runtime.append(controller)
    plan={'schema':'usersim_baseline_campaign_plan_v1','gpu_ids':[0,3,6,7],'source_root':str(core.ROOT),
        'source_sha256':{str(p):sha(p) for p in runtime},'stages':stages,
        'protocol':{'story':'secondary personalized reranking; independent from primary response metrics',
            'models':core.MODELS,'instruction':core.INSTRUCTION,'training':'none; frozen public general reranker controls',
            'rank_variants':['A','C'],'pre_registered_all_models_and_variants':True,'model_prompt_temperature_selection_on_test':False,
            'metric_unit':'author SID exact match; all collision aliases retained',
            'candidate_policy':'unchanged natural TIGER Top10 with misses; no GT injection; R@10 must remain identical',
            'history':'same official chronological window up to10; no hidden context or augmentation',
            'max_pair_tokens':8192,'truncation':'forbidden; CPU full-cohort preflight before GPU',
            'smoke':'3 validation rows, nonproduction, separately sealed GPU stage per model; no GT',
            'formal_cohorts':'full test Industrial4533/Games6142/Office4866; all A/C per model',
            'validation':'all GT-free compatibility cohorts prepared; only3-row GPU smoke, no hyperparameter selection',
            'selection_or_dropping_by_gt':False,'calibrated_user_response_claim':False,
            'metrics':['Recall@1','Recall@5','Recall@10','NDCG@5','NDCG@10','MRR@10'],
            'bootstrap':'2000 paired global user clusters, query-weighted, seed42',
            'comparisons':'same-pool TIGER + SFT4375 + jointRL4step10360; verify each UID/history/prompt/pool/model, otherwise NA',
            'scheduler':'V2; one physical GPU per stage, shared global flock, idle-only probe, never signal foreign jobs',
            'primary_queue_gate':str(core.BASE/'runs/finalization/COMPLETE.json')+'; require PASS or honest PARTIAL, never inspect metric scores for scheduling',
            'tie_break':'equal scores use original TIGER retrieval order, identical to existing Decider tie policy',
            'paper_baseline_obstacles':{'LlamaRec':'Official Llama2-7B gated, custom Llama tokenizer assertions, no released task adapter. Backbone substitution needs separate adaptation/training; not mislabeled as a ready native reproduction.',
                'InvariRank':'Default gated Llama3.2-3B and no inspected pretrained adapter release; custom attention/multiple permutations require dedicated training. Generic controls are a separate baseline class.'}}}
    atomic(base/'plan.json',plan)
    spec=importlib.util.spec_from_file_location('audited_campaign_validator',controller);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    module.validate_plan(plan)
    atomic(base/'PLAN_COMPLETE',{'status':'PASS','plan_sha256':sha(base/'plan.json'),'n_stages':len(stages),
        'runtime_source_sha256':plan['source_sha256'],'formal_gpu_inferences':12,'gpu_smokes':2,'gpu_started_by_preparation':False})
    print(json.dumps({'status':'PASS','plan':str(base/'plan.json'),'stages':len(stages)}),flush=True)


def gated_infer(args):
    gate=read(args.release_gate)
    require(gate.get('status') in ('PASS','PARTIAL'),'Primary finalization gate must be PASS or honest PARTIAL')
    argv=list(args.inference_args)
    if argv and argv[0]=='--':argv=argv[1:]
    require(argv and argv[0]=='infer','Gated stage can only run frozen-model inference')
    core.main(argv)


def report(args):
    base=Path(args.out).resolve();out=base/'report';require(not out.exists(),'Final secondary report is immutable')
    grouped={};evidence={}
    for path in sorted((base/'metrics').glob('*/*/*/metrics.json')):
        marker=read(path.parent/'COMPLETE');require(marker['status']=='PASS' and marker['files_sha256']['metrics.json']==sha(path),'Changed comparison metrics')
        result=read(path);require(result['status']=='PASS' and result['pool_recall_invariant'],'Invalid full-cohort metric')
        key=(result['domain'],result['variant']);grouped.setdefault(key,{})
        evidence[str(path)]={'sha256':sha(path),'complete_sha256':sha(path.parent/'COMPLETE')}
        for model,values in result['models'].items():
            if model in grouped[key]:require(grouped[key][model]==values,'Two control scorers disagree on shared comparator')
            grouped[key][model]=values
        for model,proof in result['comparators'].items():
            if proof['status']=='NA':grouped[key].setdefault(model,None)
    require(len(evidence)==12 and len(grouped)==6,'Need all registered 12 model/domain/variant results')
    out.mkdir();rows=[];lines=['# Frozen TIGER Top-10：通用重排对照','',
        '这是次要推荐重排实验，独立于主线用户响应模拟。两种通用公开权重均为 zero-shot 迁移，未在本实验训练或调参；不称作推荐论文原生复现。',
        '', '三域完整测试集共15,541条，每域均报告A（真实检索排名）与C（无排名信息），全部候选、历史及SID碰撞别名保持一致。R@10仅由候选池决定，重排后必须不变。',
        '', '|域|模式|模型|n|R@1|R@5|R@10|N@5|N@10|MRR@10|','|---|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for (domain,variant),models in sorted(grouped.items()):
        for model in ['tiger','decider_sft4375','decider_joint_rl4','qwen3_reranker_06b','bge_reranker_v2_m3']:
            values=models.get(model);record={'domain':domain,'variant':variant,'model':model,'n':core.COUNTS[domain]['test']}
            record.update({key:values[key] if values else None for key in ('recall_at_1','recall_at_5','recall_at_10','ndcg_at_5','ndcg_at_10','mrr_at_10')});rows.append(record)
            nums=['NA']*6 if values is None else [f'{100*values[k]:.3f}' for k in ('recall_at_1','recall_at_5','recall_at_10','ndcg_at_5','ndcg_at_10','mrr_at_10')]
            lines.append('|'+ '|'.join([domain,variant,model,str(record['n']),*nums])+'|')
    lines+=['','表中数值为百分数。NA表示旧结果未通过模型身份或逐UID/历史/候选/提示一致性检查，未强行比较。',
        '', '每份metrics.json保留逐域指标、GT不在池中的数量、相对TIGER以及相对Decider的配对用户簇bootstrap 95%区间；per_query.jsonl保留逐样本结果。相关性、评分F1和概率校准不属于本重排控制的声明。',
        '', '模型与官方用例：[Qwen3-Reranker-0.6B](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B)、[BGE-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3)。']
    (out/'report.md').write_text('\n'.join(lines)+'\n')
    with (out/'summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    atomic(out/'summary.json',{'schema':'generic_fixed_tiger_final_report_v1','status':'PASS','rows':rows,'metrics_evidence':evidence,'plan_sha256':sha(base/'plan.json')})
    atomic(out/'COMPLETE',{'status':'PASS','files_sha256':{name:sha(out/name) for name in ('report.md','summary.csv','summary.json')}})


def append(args):
    base=Path(args.out).resolve();report=base/'report/report.md';marker=read(base/'report/COMPLETE')
    require(marker['status']=='PASS','Secondary report is not sealed')
    for name,expected in marker['files_sha256'].items():require(sha(base/'report'/name)==expected,'Changed secondary report')
    path=Path(__file__).with_name('append_external_report.py')
    spec=importlib.util.spec_from_file_location('frozen_external_report_appender',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    evidence={str(base/'plan.json'):sha(base/'plan.json'),str(base/'PLAN_COMPLETE'):sha(base/'PLAN_COMPLETE'),
        str(base/'report/COMPLETE'):sha(base/'report/COMPLETE')}
    for p in (base/'metrics').glob('*/*/*/metrics.json'):evidence[str(p)]=sha(p)
    proof=module.append_report(report,'usersim-generic-reranker-controls-20261022',
        '三域冻结TIGER候选：通用公开重排模型对照',evidence,base/'report_append',root=core.ROOT,allowed_base=core.BASE)
    atomic(base/'report_append/COMPLETE.json',{'status':'PASS','audit_sha256':sha(base/'report_append/audit.json'),
        'source_report_sha256':sha(report),'prior_document_preserved_as_exact_prefix':proof['prior_document_preserved_as_exact_prefix']})


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    for command,function in [('build',build),('report',report),('append',append)]:
        p=sub.add_parser(command);p.add_argument('--out',default=str(OUT));p.set_defaults(func=function)
    p=sub.add_parser('gated-infer');p.add_argument('--release-gate',required=True)
    p.add_argument('inference_args',nargs=argparse.REMAINDER);p.set_defaults(func=gated_infer)
    args=parser.parse_args(argv);args.func(args)


if __name__=='__main__':main()
