#!/usr/bin/env python3
"""Read-only full-author-test SID ranking audit and paired Decider report."""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'src'),str(ROOT/'vendor/decider')]
from decider_usersim.amazon_natural_rerank import (NaturalRerankDataset, canonical, digest, require,
                                                  require_gt_free, validate_prediction)
from decider_usersim.sidreasoner_rerank import groups_from_catalog

DOMAINS=('amazon_industrial','amazon_games','amazon_office')
POLICIES=('sft4375','rl2084')
METHODS=('tiger',*POLICIES)
METRICS=('recall_at_1','recall_at_5','recall_at_10','ndcg_at_5','ndcg_at_10','mrr_at_10','pool_recall')
SCHEMA='sidreasoner_tiger_decider_report_v1'
RL_WARNING=('RL2084 曾在旧划分的 Amazon Games/Office/Industrial 上训练；作者文件缺少原始 ASIN、'
            '时间戳及可对齐的原始用户/事件标识，无法证明与本次验证/测试目标无重叠。'
            '因此 RL 对比仅是该权重的描述性表现，不能作为干净的域外泛化或 RL 提升证据。')
SOURCES=('scripts/report_sidreasoner_tiger_decider.py','src/decider_usersim/amazon_natural_rerank.py',
         'src/decider_usersim/sidreasoner_rerank.py')


def read(path):return json.loads(Path(path).read_text())
def rows(path):
    with Path(path).open() as handle:
        for line in handle:
            require(bool(line.strip()),'Blank prediction/label record');yield json.loads(line)
def atomic(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp');tmp.write_bytes(canonical(value)+b'\n');tmp.replace(path)


class Evidence:
    def __init__(self):self.sha={}
    def bind(self,path,expected=None):
        path=Path(path).resolve();name=str(path)
        actual=self.sha.get(name)
        if actual is None:actual=digest(path);self.sha[name]=actual
        require(expected is None or actual==expected,'Report evidence changed: '+name)
        return actual
    def seal(self,directory):
        directory=Path(directory).resolve();marker=read(directory/'COMPLETE')
        require(marker.get('status')=='PASS','Incomplete artifact: '+str(directory));self.bind(directory/'COMPLETE')
        covered=False
        for name,sha in marker.get('files_sha256',{}).items():
            path=(directory/name).resolve()
            require(not Path(name).is_absolute() and path.is_relative_to(directory),'Seal escaped artifact directory')
            self.bind(path,sha);covered=True
        if marker.get('manifest_sha256'):
            self.bind(directory/'manifest.json',marker['manifest_sha256']);manifest=read(directory/'manifest.json');covered=True
            for key,spec in manifest.get('files',{}).items():
                name=spec.get('file',key);path=(directory/name).resolve()
                require(path.is_relative_to(directory) and path.stat().st_size==spec['bytes'],'Manifest file size/path changed')
                self.bind(path,spec['sha256'])
            if manifest.get('labels_sha256'):self.bind(directory/manifest['labels_file'],manifest['labels_sha256'])
        require(covered,'Artifact completion omitted content evidence')
        return marker


def index_unique(records,label):
    result={}
    for row in records:
        sample=row['sample_id'];require(sample not in result,'Duplicate '+label+' query ID')
        result[sample]=row
    return result


def verify_training(spec,data_manifest,ranking,evidence):
    out=Path(spec['training']).resolve();config=read(out/'run_config.json');finish=read(out/'FINISHED.json')
    evidence.bind(out/'run_config.json');evidence.bind(out/'FINISHED.json')
    require(config.get('schema')=='sidreasoner_tiger_training_v1' and config.get('smoke') is False
        and config['domain']==data_manifest['domain'] and Path(config['data']).resolve()==Path(spec['data']).resolve()
        and config['n_questions']==data_manifest['counts']['train'] and config['validation_count']==data_manifest['counts']['validation']
        and not config.get('train_limit') and not config.get('validation_limit')
        and config.get('max_history')==10 and config.get('test_used_for_selection') is False,
        'TIGER fit changed the complete author train/validation protocol')
    require(finish.get('status')=='PASS' and finish.get('test_used_for_selection') is False
        and finish.get('selection_metric')=='validation_sid_ndcg_at_10'
        and finish['config_sha256']==evidence.bind(out/'run_config.json')
        and finish['progress']['next_batch']==0
        and finish['progress']['queries_seen']==finish['progress']['epoch']*data_manifest['counts']['train'],
        'TIGER training did not finish with validation-only selection and complete epochs')
    checkpoint=Path(finish['best_checkpoint']).resolve()
    require(checkpoint.is_relative_to(out/'checkpoints'),'Selected TIGER model escaped its independent domain fit')
    marker=evidence.seal(checkpoint);identity=ranking['checkpoint']
    require(set(marker.get('files_sha256',{}))=={'model.pt','training_state.pt','config.json','progress.json'}
        and marker.get('schema')=='sidreasoner_tiger_checkpoint_v1'
        and finish['best_checkpoint_complete_sha256']==evidence.bind(checkpoint/'COMPLETE')
        and Path(identity['path']).resolve()==checkpoint and identity['complete_sha256']==evidence.bind(checkpoint/'COMPLETE')
        and identity['files_sha256']==marker['files_sha256'] and identity['config']==config==read(checkpoint/'config.json')
        and identity['progress']==read(checkpoint/'progress.json')
        and identity['progress']['best_validation']==finish['best_validation']
        and finish['best_validation']['n_questions']==data_manifest['counts']['validation'],
        'Ranking did not use the completed validation-selected TIGER weight')
    require(ranking['data_identity']==config['data_identity']==finish['data_identity'],
            'TIGER ranking and fit used different corpus identities')
    identity=config['data_identity'];data=Path(spec['data']).resolve()
    require(Path(identity['path']).resolve()==data and identity['manifest_sha256']==evidence.bind(data/'manifest.json')
        and identity['complete_sha256']==evidence.bind(data/'COMPLETE')
        and identity['files_sha256']==read(data/'COMPLETE')['files_sha256'],
        'TIGER fit identity differs from the actual released data bytes')
    for name,sha in config['source_sha256'].items():evidence.bind(ROOT/name if not Path(name).is_absolute() else name,sha)
    return {'checkpoint':str(checkpoint),'best_validation':finish['best_validation'],
            'completed_epochs':finish['progress']['epoch'],'test_used_for_selection':False,
            'independent_baseline_implementation':True}


def evaluation_audit(directory,dataset):
    # The dedicated wrapper checks all policy/base tensors, rank journals and
    # joint softmax without loading any model or allocating a GPU.
    from evaluate_decider_sidreasoner_rerank import audit_evaluation
    return audit_evaluation(directory,dataset=dataset)


def load_domain(domain,spec,protocol,evidence):
    data=Path(spec['data']).resolve();evidence.seal(data);manifest=read(data/'manifest.json')
    require(manifest.get('schema')=='sidreasoner_tiger_data_v1' and manifest.get('smoke') is False
        and manifest.get('author_sids_unchanged') is True and manifest.get('split_rows_unchanged') is True
        and manifest.get('max_history')==10 and manifest.get('domain')==domain,
        'Report requires the unchanged full author data, including duplicate rows')
    expected=protocol['domains'][domain]['splits']['test']['n_rows']
    require(manifest['counts']['test']==expected,'Author test count changed')
    for path,sha in manifest['source_files_sha256'].items():evidence.bind(path,sha)
    catalog=read(data/'catalog.json');groups=groups_from_catalog(catalog)
    truth=list(rows(data/'test.jsonl'));queries=list(rows(data/'queries_test.jsonl'))
    truthmap=index_unique(truth,'author test');querymap=index_unique(queries,'GT-blind author test')
    require(len(truth)==len(queries)==expected and list(truthmap)==list(querymap),'Author query rows were omitted, reordered, or deduplicated')
    for i,row in enumerate(truth):
        require(row['sample_id']==f'{domain}:test:{i:08d}' and row['domain']==domain and row['split']=='test'
            and row['target_sid'] in groups
            and row['target_item_id'] in {item['item_id'] for item in groups[row['target_sid']]}
            and {k:v for k,v in row.items() if not k.startswith('target_')}==queries[i],
            'Physical author row or GT-blind projection changed')
        require_gt_free(queries[i])
    rankdir=Path(spec['rank']).resolve();evidence.seal(rankdir);rankmanifest=read(rankdir/'ranking_manifest.json')
    rankconfig=read(rankdir/'run_config.json')
    require(rankconfig.get('schema')=='sidreasoner_tiger_rank_config_v1'
        and all(rankmanifest.get(key)==value for key,value in rankconfig.items() if key!='schema'),
        'Published ranking manifest differs from its actual frozen rank configuration')
    require(rankmanifest.get('schema')=='sidreasoner_tiger_rank_v1' and rankmanifest.get('status')=='PASS'
        and rankmanifest.get('domain')==domain and rankmanifest.get('split')=='test'
        and rankmanifest.get('n_questions')==expected and rankmanifest.get('k')==10
        and rankmanifest.get('beam_size')==10 and rankmanifest.get('length_penalty')==0.
        and rankmanifest.get('full_catalog') is True and rankmanifest.get('seen_filter') is False
        and rankmanifest.get('metric_supervision_not_read') is True and rankmanifest.get('gt_injection') is False
        and rankmanifest['queries_sha256']==evidence.bind(data/'queries_test.jsonl')
        and rankmanifest['predictions_sha256']==evidence.bind(rankdir/'predictions.jsonl'),
        'TIGER ranking changed full-catalog beam-10/no-seen-mask/no-injection protocol')
    selected=verify_training(spec,manifest,rankmanifest,evidence)
    rankings=index_unique(rows(rankdir/'predictions.jsonl'),'natural TIGER ranked')
    require(set(rankings)==set(truthmap),'Natural TIGER pool omitted official queries')
    for row in rankings.values():
        require_gt_free(row);sample=row['sample_id'];sids=row['candidate_sids'];scores=row['candidate_scores']
        require(all(row.get(k)==v for k,v in querymap[sample].items())
            and len(sids)==len(set(sids))==len(scores)==10 and set(sids)<=set(groups)
            and row['candidate_item_groups']==[[item['item_id'] for item in groups[sid]] for sid in sids]
            and all(type(v) in (float,int) and math.isfinite(v) for v in scores)
            and scores==sorted(scores,reverse=True)
            and row['checkpoint_sha256']==rankmanifest['checkpoint']['files_sha256']['model.pt'],
            'Natural SID pool duplicated a class, dropped group aliases, or changed inputs')
    native=Path(spec['native']).resolve();labelsdir=Path(spec['labels']).resolve()
    evidence.seal(native);evidence.seal(labelsdir);dataset=NaturalRerankDataset(native)
    labels_manifest=read(labelsdir/'manifest.json');labels=list(rows(labelsdir/labels_manifest['labels_file']))
    require(labels_manifest['schema']=='sidreasoner_rerank_labels_v1' and labels_manifest['n_questions']==expected
        and labels_manifest['native_manifest_sha256']==evidence.bind(native/'manifest.json')
        and dataset.manifest.get('candidate_unit')=='author_semantic_id_group'
        and dataset.manifest['n_questions']==len(dataset.rows)==len(labels)==expected,
        'Native/metric cache changed the complete SID-group test denominator')
    labelmap=index_unique(labels,'independent SID labels');nativemap=index_unique(dataset.rows,'native SID')
    require(set(labelmap)==set(nativemap)==set(truthmap),'Independent SID labels/native omitted author targets')
    for sample,label in labelmap.items():
        row=truthmap[sample];record=nativemap[sample];rank=rankings[sample]
        require(all(label[k]==row[k] for k in ('sample_id','domain','user_id','split','target_item_id','target_sid'))
            and label['target_group_size']==len(groups[row['target_sid']])
            and record['candidate_unit']=='author_semantic_id_group'
            and record['candidate_item_ids']==rank['candidate_sids'] and record['candidate_scores']==rank['candidate_scores']
            and record['candidate_sid_item_groups']==rank['candidate_item_groups']
            and record['history_available_count']==record['history_kept_count']==len(row['history_sids'])
            and record['history_start_index']==0,
            'Independent GT, SID collision group, natural pool, or complete history changed')
    predictions={};identities={}
    require(set(spec['evaluations'])==set(POLICIES),'Need both authorized Decider policies')
    for policy in POLICIES:
        directory=Path(spec['evaluations'][policy]).resolve();cfg,records=evaluation_audit(directory,dataset)
        evidence.seal(directory);predictions[policy]=index_unique(records,policy+' prediction')
        require(cfg['policy']==policy and Path(cfg['data']).resolve()==native and set(predictions[policy])==set(truthmap),
                'Decider policy or full test coverage changed')
        for key in ('base','adapter'):
            identity=cfg[key]
            for name,sha in identity['files_sha256'].items():evidence.bind(Path(identity['path'])/name,sha)
        if cfg['base'].get('model_lock_path'):
            evidence.bind(cfg['base']['model_lock_path'],cfg['base']['model_lock_sha256'])
        for name,sha in cfg['source_sha256'].items():evidence.bind(ROOT/name if not Path(name).is_absolute() else name,sha)
        identities[policy]=cfg['adapter']
        for sample,row in predictions[policy].items():validate_prediction(row,nativemap[sample])
    output=[]
    for row in truth:
        sample=row['sample_id'];target=row['target_sid'];pools={'tiger':rankings[sample]['candidate_sids'],
            **{p:predictions[p][sample]['reranked_item_ids'] for p in POLICIES}}
        models={method:rank_values(order.index(target)+1 if target in order else None) for method,order in pools.items()}
        require(len({m['recall_at_10'] for m in models.values()})==1,'Fixed SID-pool Recall@10 invariant failed')
        output.append({'sample_id':sample,'domain':domain,'user_id':row['user_id'],'target_sid':target,
            'target_group_size':len(groups[target]),'collision_target':len(groups[target])>1,'models':models})
    return output,selected,identities


def rank_values(rank):
    require(rank is None or type(rank) is int and 1<=rank<=10,'Invalid Top-10 SID rank')
    hit=rank is not None
    return {'gt_sid_rank':rank,'recall_at_1':int(hit and rank<=1),'recall_at_5':int(hit and rank<=5),
        'recall_at_10':int(hit),'ndcg_at_5':1/math.log2(rank+1) if hit and rank<=5 else 0.,
        'ndcg_at_10':1/math.log2(rank+1) if hit else 0.,'mrr_at_10':1/rank if hit else 0.,'pool_recall':int(hit)}


def summary(records):
    n=len(records)
    return {method:{'n_questions':n,'gt_absent_count':sum(not row['models'][method]['pool_recall'] for row in records),
        **{key:math.fsum(row['models'][method][key] for row in records)/n if n else None for key in METRICS}} for method in METHODS}


def paired(records,left,right,*,resamples=2000,seed=42):
    groups={}
    for row in records:
        # Author IDs are local encodings; matching strings across domains do not
        # establish shared users and must not be combined into one cluster.
        key=(row['domain'],row['user_id']);entry=groups.setdefault(key,np.zeros(1+len(METRICS)))
        entry[0]+=1
        entry[1:]+=np.array([row['models'][right][m]-row['models'][left][m] for m in METRICS])
    require(groups and resamples>=20,'Nonempty paired cohort and at least 20 resamples required')
    values=np.stack([groups[key] for key in sorted(groups)]);rng=np.random.default_rng(seed)
    samples=np.empty((resamples,len(METRICS)))
    for i in range(resamples):
        selected=rng.integers(0,len(values),len(values));draw=values[selected].sum(axis=0);samples[i]=draw[1:]/draw[0]
    low,high=np.quantile(samples,[.025,.975],axis=0);totals=values.sum(axis=0)
    return {'n_questions':len(records),'delta_right_minus_left':dict(zip(METRICS,map(float,totals[1:]/totals[0]))),
        'same_candidate_pool':True,'clean_rl_gain_evidence':False if 'rl2084' in (left,right) else None,
        'paired_ci95':{'n_users':len(groups),'resamples':resamples,'seed':seed,
            'unit':'(domain, author_user_id) clustered paired query-weighted bootstrap',
            'intervals':{key:{'low':float(a),'high':float(b)} for key,a,b in zip(METRICS,low,high)}}}


def summarize_report(records,*,resamples=2000,seed=42):
    require(len(records)==len({r['sample_id'] for r in records}),'Report duplicated query IDs')
    scopes={'overall':records,**{d:[r for r in records if r['domain']==d] for d in DOMAINS}}
    metrics={scope:summary(group) for scope,group in scopes.items()}
    comparisons={}
    for left,right in (('tiger','sft4375'),('tiger','rl2084'),('sft4375','rl2084')):
        comparisons[right+'_minus_'+left]={scope:paired(group,left,right,resamples=resamples,seed=seed)
                                          for scope,group in scopes.items() if group}
    subsets={name:{scope:summary([r for r in group if r['collision_target']==value]) for scope,group in scopes.items()}
             for name,value in (('collision_targets',True),('noncollision_targets',False))}
    return metrics,comparisons,subsets


def markdown(payload):
    lines=['# SIDReasoner 官方划分：TIGER 与 Decider 重排','',
        '**主指标是 SID 组命中，不是唯一商品或 ASIN 准确率。**','',
        '**RL 对照限制：'+RL_WARNING+'**','',
        'SFT4375 的本次微调数据仅来自 KuaiSAR、MovieLens 和 MMLU；该结论不包含基础模型预训练暴露。',
        f"每域独立训练新 TIGER；完整保留官方测试 {payload['n_questions']:,} 行，包括 Games 的 96 个重复行。",
        '全 catalog SID 前缀约束 beam=10、length_penalty=0；不屏蔽已看 SID，不插入 GT，不按命中筛题。',
        '每个候选对应一个 distinct SID，碰撞组展示全部关联商品标题；SFT/RL 使用同池、同顺序、同完整历史，按 T=1 选择概率重排。','',
        '| 范围 | 方法 | N | R@5 | NDCG@5 | R@10 | NDCG@10 | MRR@10* | GT未召回 |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for scope,methods in payload['metrics'].items():
        for method,v in methods.items():
            lines.append(f"| {scope} | {method} | {v['n_questions']} | {v['recall_at_5']:.6f} | {v['ndcg_at_5']:.6f} | "
                         f"{v['recall_at_10']:.6f} | {v['ndcg_at_10']:.6f} | {v['mrr_at_10']:.6f} | {v['gt_absent_count']} |")
    lines+=['','*MRR@10 为额外诊断，不是论文主指标。单 GT 下 Recall 等于 Hit。GT 未进入池也保留分母。',
        '固定 Top-10 内重排的 Recall@10 必须保持不变；排序变化看 R@5、NDCG@5/@10。','',
        '## 碰撞目标子集','', '| 范围 | 碰撞目标数 | 非碰撞目标数 |','|---|---:|---:|']
    for scope in payload['metrics']:
        lines.append(f"| {scope} | {payload['subsets']['collision_targets'][scope]['tiger']['n_questions']} | "
                     f"{payload['subsets']['noncollision_targets'][scope]['tiger']['n_questions']} |")
    lines+=['','碰撞与非碰撞子集的完整三策略指标见 comparison.json；子集不能替代主结果。','',
        '## 配对变化与95%区间','', '| 比较（右减左） | 范围 | 指标 | Δ | 95%区间 |',
        '|---|---|---|---:|---|']
    for pair,scopes in payload['comparisons'].items():
        for scope,row in scopes.items():
            for key in ('recall_at_5','ndcg_at_5','ndcg_at_10'):
                ci=row['paired_ci95']['intervals'][key]
                lines.append(f"| {pair} | {scope} | {key} | {row['delta_right_minus_left'][key]:.6f} | [{ci['low']:.6f}, {ci['high']:.6f}] |")
    lines+=['','按 (domain, author_user_id) 成组配对 bootstrap；跨域相同编码不视为同一用户。区间未作多重比较校正。',
        '涉及 RL2084 的差值及区间仅描述该权重；即使区间为正，也不能消除旧训练数据暴露疑点。','',
        '## 复现口径与限制','',
        '采用作者原始发布文件及划分，不自行去重、重新切分或补样本。Industrial 验证集实际 4,532 行，论文表列 4,533 行。',
        '论文文字描述逐用户时间 8:1:1；父仓库代码对构造后的窗口按目标时间全局排序再 8:1:1。发布 CSV 没有时间戳，不能独立认证逐用户切分或物理事件不重叠。',
        '不同划分存在相同可见 SID 历史与 GT；该现象与完整行重复、物理事件泄漏分别记录于协议审计。',
        'TIGER 是按论文架构和作者公开数据协议独立实现；作者未发布其 TIGER 基线训练代码，不声称逐位复现论文权重。','',
        '[原论文 §4.1.1](https://arxiv.org/html/2603.23183v2#S4.SS1.SSS1)、'
        '[作者代码与数据](https://github.com/HappyPointer/SIDReasoner/tree/2575927501d3412100c02cd8921867ec1f60a4d4)、'
        '[官方指标实现](https://github.com/HappyPointer/SIDReasoner/blob/2575927501d3412100c02cd8921867ec1f60a4d4/calc.py#L55)、'
        '[父仓库数据处理](https://github.com/AkaliKong/MiniOneRec/blob/5f4f733cfda387f7f6f8f158db0d300eed9471c6/data/amazon18_data_process.py#L276)。','']
    return '\n'.join(lines)


def build_report(config_path,out,*,resamples=2000,seed=42):
    config_path=Path(config_path).resolve();out=Path(out).resolve();config=read(config_path);evidence=Evidence()
    require(config.get('schema')=='sidreasoner_tiger_decider_report_config_v1' and config.get('status')=='PASS'
        and set(config.get('domains',{}))==set(DOMAINS) and bool(config.get('evidence_sha256')),'Invalid explicit SID report configuration')
    if (out/'COMPLETE').exists():
        complete=read(out/'COMPLETE')
        require(complete['config_sha256']==digest(config_path) and complete['bootstrap']=={'resamples':resamples,'seed':seed},'Completed report configuration changed')
        for name,sha in complete['files_sha256'].items():require(digest(out/name)==sha,'Completed report output changed')
        for name,sha in complete['evidence_sha256'].items():require(digest(name)==sha,'Completed report input evidence changed')
        return read(out/'comparison.json')
    permitted={'comparison.json','comparison.json.tmp','report.md','report.md.tmp','per_query.jsonl','per_query.jsonl.tmp'}
    require(not out.exists() or all(path.name in permitted for path in out.iterdir()),
            'Report directory contains unrelated files; refuse overwriting')
    out.mkdir(parents=True,exist_ok=True);evidence.bind(config_path)
    for path,sha in config['evidence_sha256'].items():evidence.bind(path,sha)
    protocol_path=Path(config['protocol_audit']).resolve();evidence.bind(protocol_path);protocol=read(protocol_path)
    require(protocol.get('schema')=='sidreasoner_author_protocol_audit_v1' and protocol.get('status')=='PASS'
        and protocol['metric_regression']['status']=='PASS'
        and protocol['model_exposure']['sft4375']['no_amazon_finetuning_domains'] is True,
        'Official protocol audit/metric regression or clean SFT fine-tuning provenance is missing')
    for path,sha in protocol['evidence_sha256'].items():evidence.bind(path,sha)
    all_records=[];selected={};identities={}
    for domain in DOMAINS:
        records,selected[domain],policies=load_domain(domain,config['domains'][domain],protocol,evidence)
        for policy,identity in policies.items():
            require(policy not in identities or identities[policy]==identity,'Compared Decider weights differ across domains')
            identities[policy]=identity
        all_records.extend(records)
    metrics,comparisons,subsets=summarize_report(all_records,resamples=resamples,seed=seed)
    for name in SOURCES:evidence.bind(ROOT/name)
    payload={'schema':SCHEMA,'status':'PASS','n_questions':len(all_records),'unit':'author_semantic_id_group',
        'metrics':metrics,'comparisons':comparisons,'subsets':subsets,'gt_injection':False,'seen_filter':False,
        'all_official_test_rows_preserved':True,'duplicate_rows_preserved':True,'fixed_pool_recall_at_10_invariant':True,
        'rl2084_clean_independent_control':False,'rl2084_interpretation_warning':RL_WARNING,
        'sft4375_amazon_finetuning_exposure':False,'foundation_pretraining_exposure':'unknown',
        'selected_tiger_models':selected,'decider_policy_identities':identities,'protocol_audit':str(protocol_path),
        'evidence_sha256':evidence.sha,'primary_metrics':['recall_at_5','ndcg_at_5','recall_at_10','ndcg_at_10'],
        'confidence_intervals':{'resamples':resamples,'seed':seed,'unit':'(domain, author_user_id) cluster'},
        'paper_table_comparability':'Same released split and SID metric protocol; independent TIGER implementation, not identical unpublished baseline code/weights. Old 5000-query Amazon results use different catalog/split/history/masking and are not directly comparable.'}
    atomic(out/'comparison.json',payload)
    with (out/'per_query.jsonl').open('wb') as handle:
        for row in all_records:handle.write(canonical(row)+b'\n')
    (out/'report.md').write_text(markdown(payload))
    atomic(out/'COMPLETE',{'schema':SCHEMA,'status':'PASS','config_sha256':digest(config_path),
        'bootstrap':{'resamples':resamples,'seed':seed},'evidence_sha256':evidence.sha,
        'files_sha256':{name:digest(out/name) for name in ('comparison.json','report.md','per_query.jsonl')}})
    return payload


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--config',required=True);parser.add_argument('--out',required=True)
    parser.add_argument('--resamples',type=int,default=2000);parser.add_argument('--seed',type=int,default=42)
    args=parser.parse_args(argv);result=build_report(args.config,args.out,resamples=args.resamples,seed=args.seed)
    print(json.dumps({'status':'PASS','n_questions':result['n_questions'],'report':str(Path(args.out).resolve()/'report.md')}))


if __name__=='__main__':main()
