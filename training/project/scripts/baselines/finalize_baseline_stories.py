#!/usr/bin/env python3
"""Read-only assembly of the preregistered simulator and reranker stories.

This is a report consumer, never a scorer. No row JSONL is decoded. In the final
deep verification only, a directly declared raw payload may be streamed for SHA;
transitive raw evidence is inherited explicitly from the producer, not re-audited.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import time

ROOT = Path(__file__).resolve().parents[2]
BASE = Path('/data3/lyq/usersim_baselines_20261022')
SCHEMA = 'usersim_final_baseline_stories_v1'
ANCHOR = 'usersim-final-main-secondary-stories-20261023'
TITLE = '用户模拟器与推荐重排：全部预声明实验的统一汇总'
CAMPAIGN_SCHEMA = 'usersim_baseline_campaign_state_v1'
COMPARISON_SCHEMA = 'usersim_baseline_comparison_v1'
SOURCES = (
    'scripts/baselines/finalize_baseline_stories.py',
    'scripts/baselines/append_external_report.py',
    'scripts/append_mixed_experiment_report.py',
    'scripts/baselines/finalize_campaign.py',
    'scripts/baselines/source_main_supplement.py',
    'scripts/baselines/source_main_supplement_recovery.py',
    'scripts/baselines/finalize_proper_score_external.py',
    'scripts/baselines/prepare_parent_supplement.py',
    'scripts/baselines/prepare_reranker_controls_campaign.py',
    'scripts/baselines/report_joint_ce_control.py',
    'scripts/baselines/prepare_ce_control_campaign_v2.py',
    'scripts/baselines/run_campaign.py',
    'scripts/baselines/run_campaign_v2.py',
)
RAW_SUFFIXES = {'.jsonl', '.npy', '.npz', '.bin', '.safetensors', '.pt', '.pth'}
TEXT_SUFFIXES = {'.json', '.md', '.csv', '.py', '.log', '.txt', '.yaml', '.yml', '.jinja', '.toml'}
SCIENCE_BOUNDARIES = (
    '主线是给定冻结用户历史和候选问题的一步离散响应概率模拟；当前结果不等于多轮闭环环境、干预因果效应或完整用户数字孪生。副线是固定自然候选池的推荐重排。',
    '采样口径更正优先于旧报告中的natural措辞：KuaiSAR全196165题来自资格筛选后时间窗曝光的无标签随机样本；匹配20000题为每任务UID哈希2000题，并不恢复人口分布。MovieLens全10000题及匹配10000题原本就是十档评分各1000的均衡集，包含2764个较早截点，并非纯每用户最后事件。较早截点或均衡采样本身不等于标签泄漏；历史past-only主要依赖既有构建契约，不能夸大为本汇总逐条时间戳复核。',
    '七域主评测完整31695题；固定MIND3999诊断仅从MIND4000中共同排除一个已知重合事件，不是另一个完整七域样本，也不能证明公开权重无污染。Amazon公开数据存在原始ID与重索引ID不可直接核对的情况；未匹配不表示可证明无曝光。历史测试结果已被观察，不称完全未接触的确认性测试。',
    'UserMirrorer与Qwen2.5-3B父权重对照使用同提示、分词器、历史、选项计分及各arm计算预算，主要隔离权重差异；与Decider比较并非同骨干、同容量或同训练数据控制。direct与reasoning均预声明并全部报告，不按测试表现选arm。',
    'OSim/MIMESIS是公开权重向本次MCQ响应问题的task-transfer适配，不是其论文原生会话benchmark完整复现；通用reranker给出文本相关性分数，不应解释为用户行为概率。Uniform的确定性argmax含固定tie-break，其F1不是随机采样期望F1。',
    '评分与有序行为保留各任务声明的取值；watch_ratio/watch_time为档位index，不是实际播放比例或秒数。均衡OOD及MovieLens的NLL/Brier/RPS/ECE描述冻结采样集，不能宣称部署人口概率校准。NLL/Brier/RPS反映概率fidelity，期望评分MAE不是proper distributional score。',
    '配对whole-user bootstrap置信区间仅按原组件声明的domain/task、metric、seed和重采样次数引用；点态区间没有多重比较校正，概率损失CI不表示Accuracy或Macro-F1差异显著；相关系数退化NULL保持NULL。跨域用户ID须按(domain,user_id)区分，不额外混池计算。',
    '历史jointRL实际目标是detached KL-tilted soft-target cross-entropy + 0.001 forward KL(policy||冻结SFT4375)，不是早期0.8期望损失+0.2CE，也不是采样GRPO。matched CE将target换成GT one-hot并保留同KL、初始/参考SFT、同额外Amazon数据、ABC3+C1、优化器和四轮预算；同epoch比较用于约束训练目标归因，不代表唯一RL算法因果识别。四轮都报告，不按测试选epoch。',
    '重排分两张口径表：TIGER为作者SID-group credit；SASRec/Caser/GRU4Rec/HSTU/LETTER collision-v2为actual-item精确匹配，不能跨表直接算提升。固定自然Top10，无GT注入，无seen过滤，GT缺失保留全分母；R@10由候选池决定，重排不增加召回池。',
    '既有36个jointRL4重排cohort中仅6个TIGER池有同池SFT4375；其余30个actual-item池缺失SFT对照，保留真实NA，不把旧分域RL改名SFT。history empirical prior的MIND为NA：positive-only点击历史没有非点击曝光分母，不填均匀概率。',
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def now():
    return datetime.now(timezone.utc).isoformat()


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, 'Duplicate JSON key: ' + key)
        result[key] = value
    return result


def read(path):
    path = Path(path)
    require(path.suffix != '.jsonl' and path.suffix not in RAW_SUFFIXES,
            'Raw rows/arrays must never be decoded by this report: ' + str(path))
    return json.loads(path.read_text(), object_pairs_hook=_pairs,
                      parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def hash_bytes(content):
    return hashlib.sha256(content).hexdigest()


def atomic(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f'.tmp.{os.getpid()}')
    with temp.open('w') as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n'); handle.flush(); os.fsync(handle.fileno())
    temp.replace(path)


def stable(path, payload):
    path = Path(path)
    if path.exists():
        require(read(path) == payload, 'Refusing changed sealed artifact: ' + str(path))
    else:
        atomic(path, payload)


def source_identity():
    return {str(ROOT / name): digest(ROOT / name) for name in SOURCES}


def components(base):
    """Fixed registry: paths are never selected from available test results."""
    r = Path(base).resolve() / 'runs'
    return [
        dict(key='primary', title='主线：公开模型与基础对照', directory=str(r/'finalization'), marker='COMPLETE.json',
             schema='usersim_baseline_finalization_v1', statuses=['PASS','PARTIAL','FAIL'],
             producer='scripts/baselines/finalize_campaign.py', anchor='usersim-baselines-20261022-final',
             append='append_transaction', append_flag='appended_to_exp_res',
             controllers=[str(r/'campaign'/f'{key}_execution') for key in ('response','response_audit','usermirrorer','generic_simulators')]),
        dict(key='source_matched', title='主线：同UID源内匹配对照', directory=str(r/'source_main_supplement_recovery_v2'), marker='COMPLETE.json',
             schema='usersim_source_matched_supplement_v1', statuses=['PASS','PARTIAL','FAIL'],
             producer='scripts/baselines/source_main_supplement_recovery.py',
             anchor='usersim-source-matched30000-20261022-cpu-audit-recovery-v2', append='append_transaction', append_flag='exp_res_appended',
             controllers=[str(r/'campaign'/f'{key}_execution') for key in ('response','response_audit')]+[str(r/'campaign/source_native_execution_v2')]),
        dict(key='proper_scores', title='主线：公开模型概率损失配对区间', directory=str(r/'proper_score_external'), marker='COMPLETE.json',
             schema='usersim_public_probability_fidelity_supplement_v1', statuses=['PASS','PARTIAL','FAIL'],
             producer='scripts/baselines/finalize_proper_score_external.py', anchor='usersim-public-probability-fidelity-20261022',
             append='append_transaction', append_flag='appended_to_exp_res', controllers=[]),
        dict(key='parent_weights', title='主线：UserMirrorer父权重对照', directory=str(r/'parent_supplement'), marker='COMPLETE.json',
             schema='usermirrorer_parent_weight_supplement_v1', statuses=['PASS'],
             producer='scripts/baselines/prepare_parent_supplement.py', anchor='usermirrorer-parent-contrast-20261022',
             append='append_transaction', append_flag='appended_to_exp_res', controllers=[str(r/'parent_supplement/execution')]),
        dict(key='generic_rerank', title='副线：通用公开模型固定TIGER池重排', directory=str(r/'reranker_controls/report'), marker='COMPLETE',
             schema=None, statuses=['PASS'], producer='scripts/baselines/prepare_reranker_controls_campaign.py',
             anchor='usersim-generic-reranker-controls-20261022', append='../report_append', append_flag=None,
             controllers=[str(r/'reranker_controls/execution')]),
        dict(key='matched_ce', title='主/副线：同数据同预算CE+KL控制', directory=str(r/'joint_ce_control/report'), marker='COMPLETE.json',
             schema='matched_joint_ce_four_epoch_report_v1', statuses=['PASS','PARTIAL'],
             producer='scripts/baselines/report_joint_ce_control.py', anchor='joint-ce-same-kl-matched-four-epoch-20261022',
             append='append_transaction', append_flag='appended_to_exp_res', controllers=[str(r/'campaign/joint_ce_control_execution_v2')]),
    ]


def required_payloads(key):
    return {
        'primary':('plan.json','PREPARED.json','availability.json','registry.json','report.md'),
        'source_matched':('plan.json','PREPARED.json','availability.json','registry.json','report.md'),
        'proper_scores':('plan.json','PREDECLARED.json','runtime_request.json','RUNTIME_PREPARED.json','branch_outcomes.json','report.md'),
        'parent_weights':('preregistration.json','PREPARED.json','science_scope.json','registry.json','report.md','comparison/COMPLETE','exclude_known_event_overlap/comparison/COMPLETE'),
        'generic_rerank':('report.md','summary.csv','summary.json'),
        'matched_ce':('report_recipe.json','comparison.json','report.md'),
    }[key]


def prerequisites(base):
    r = Path(base)/'runs'
    names = (
        'finalization/plan.json','finalization/PREPARED.json',
        'source_main_supplement_recovery_v2/plan.json','source_main_supplement_recovery_v2/PREPARED.json',
        'source_main_supplement_recovery_v2/recovery_registration.json',
        'proper_score_external/plan.json','proper_score_external/PREDECLARED.json',
        'proper_score_external/runtime_request.json','proper_score_external/RUNTIME_PREPARED.json',
        'parent_supplement/preregistration.json','parent_supplement/PREPARED.json','parent_supplement/science_scope.json',
        'reranker_controls/plan.json','reranker_controls/PLAN_COMPLETE',
        'joint_ce_control/protocol.json','campaign/joint_ce_control_plan_v2.json',
        'comparison_history/COMPLETE','history_priors_v2/COMPLETE','history_priors_v2/run_config.json',
        'secondary_existing_results/COMPLETE.json','audits/source_sampling_semantics.json',
        'final_story_preparation/method_catalog.json','final_story_preparation/method_catalog.md',
    )
    return [r/name for name in names]


def prepare(base=BASE, out=None, *, root=ROOT):
    base = Path(base).resolve(); out = Path(out or base/'runs/final_stories').resolve()
    require(out.is_relative_to(base) and out != base, 'All new report outputs must be inside data3 BASE')
    out.mkdir(parents=True, exist_ok=True)
    recipe = dict(schema=SCHEMA+'_recipe', base=str(base), out=str(out), canonical_root=str(Path(root).resolve()),
                  components=components(base), source_sha256=source_identity(),
                  prerequisite_sha256={str(p.resolve()):digest(p) for p in prerequisites(base)},
                  append_anchor=ANCHOR, raw_policy='No JSONL decoding; final direct files streamed forSHA only; transitive raw evidence inherited, not independently rehashed',
                  selection='Fixed six scopes and all predeclared arms/epochs; no scoring, fitting, CI recomputation or test-based selection',
                  scientific_boundaries=list(SCIENCE_BOUNDARIES))
    stable(out/'recipe.json', recipe)
    stable(out/'PREPARED.json', dict(schema=SCHEMA+'_prepared', status='PASS', recipe_sha256=digest(out/'recipe.json'),
                                    source_sha256=recipe['source_sha256']))
    return recipe


def verify_recipe(out):
    out = Path(out).resolve(); p = read(out/'recipe.json'); seal = read(out/'PREPARED.json')
    require(p.get('schema') == SCHEMA+'_recipe' and seal.get('schema') == SCHEMA+'_prepared' and seal.get('status') == 'PASS', 'Unknown master preparation schema')
    require(p['out'] == str(out) and out.is_relative_to(Path(p['base'])) and p['components'] == components(p['base']), 'Changed fixed scope registry/output')
    require(seal['recipe_sha256'] == digest(out/'recipe.json') and p['source_sha256'] == seal['source_sha256'] == source_identity(), 'Prepared master source/recipe changed; explicit audited revision required')
    require(p['scientific_boundaries'] == list(SCIENCE_BOUNDARIES) and p['append_anchor'] == ANCHOR, 'Scientific scope changed')
    for name, want in p['prerequisite_sha256'].items():
        require(digest(name) == want, 'Changed preregistration/static evidence: ' + name)
    return p


def marker_identity(spec, payload):
    require(payload.get('schema') == spec['schema'] and (spec['schema'] is not None or 'schema' not in payload), 'Unknown component schema: '+spec['key'])
    require(payload.get('status') in spec['statuses'], 'Unknown component scientific status: '+spec['key'])


def controller_snapshot(directory):
    directory = Path(directory); marker = directory/'COMPLETE.json'
    if not marker.exists():
        return {'directory':str(directory), 'terminal':False, 'status':'PENDING_OR_RUNNING'}
    seal = read(marker); cfg = read(directory/'campaign_config.json'); state = read(directory/'status.json')
    require(seal.get('schema') == cfg.get('schema') == state.get('schema') == CAMPAIGN_SCHEMA, 'Unknown controller schema')
    require(seal.get('status') in ('PASS','FAIL') and seal['status_sha256'] == digest(directory/'status.json'), 'Controller terminal seal is invalid')
    require(seal['plan_sha256'] == cfg['plan_sha256'] == state['plan_sha256'] == digest(cfg['plan_path']), 'Controller plan changed')
    require(seal['controller_source_sha256'] == cfg['controller_source_sha256'] == state['controller_source_sha256'], 'Controller source identity differs')
    stages = state['stages']; require(stages and all(s.get('status') in ('PASS','FAIL') for s in stages.values()), 'Controller sealed pending stages')
    require((seal['status']=='PASS') == all(s['status']=='PASS' for s in stages.values()), 'Controller summary disagrees with stages')
    return {'directory':str(directory), 'terminal':True, 'status':seal['status'], 'seal_sha256':digest(marker)}


def inspect_component(spec):
    directory = Path(spec['directory']); marker = directory/spec['marker']
    if marker.exists():
        payload = read(marker); marker_identity(spec, payload)
        return dict(key=spec['key'], title=spec['title'], status=payload['status'], terminal=True,
                    marker=str(marker), marker_sha256=digest(marker), scientific_status=payload['status'])
    failures = []
    for error in sorted(directory.glob('*ERROR.json')):
        payload = read(error)
        if payload.get('status') == 'FAIL':
            failures.append(dict(path=str(error), sha256=digest(error), reason='Explicit producer error; needs recovery'))
    snapshots = [controller_snapshot(p) for p in spec['controllers']]
    failures += [s for s in snapshots if s['terminal'] and s['status']=='FAIL']
    return dict(key=spec['key'], title=spec['title'], terminal=False,
                status='NEEDS_RECOVERY' if failures else 'WAITING', failures=failures, controllers=snapshots,
                reason='A missing report is not inferred complete from pending or successful producer execution')


class Verifier:
    def __init__(self, base, root):
        self.allowed = (Path(base).resolve(), Path(root).resolve())
        self.verified = {}; self.inherited = {}; self.direct_raw = {}

    def path(self, name, directory, *, local=False):
        candidate = Path(name); p = (Path(directory)/candidate).resolve()
        require(any(p.is_relative_to(root) for root in self.allowed), 'Evidence path outside fixed roots: '+str(p))
        if local and not candidate.is_absolute():
            require(p.is_relative_to(Path(directory).resolve()), 'Relative seal payload escapes its producer directory')
        return p

    @staticmethod
    def value(value):
        if isinstance(value, str):
            sha, n = value, None
        elif isinstance(value, dict) and set(value) <= {'sha256','bytes'} and 'sha256' in value:
            sha, n = value['sha256'], value.get('bytes')
            require(n is None or isinstance(n, int) and not isinstance(n,bool) and n>=0, 'Invalid declared byte count')
        else:
            raise ValueError('Unknown seal hash mapping value')
        require(isinstance(sha,str) and re.fullmatch('[0-9a-f]{64}',sha), 'Invalid SHA256 declaration')
        return sha, n

    def pin(self, name, value, directory, *, direct=False):
        p = self.path(name,directory,local=direct); sha,n = self.value(value); key = str(p)
        previous = self.verified.get(key, self.inherited.get(key,{}).get('sha256'))
        require(previous is None or previous == sha, 'Conflicting declarations for '+key)
        raw = p.suffix in RAW_SUFFIXES
        require(p.is_file(), 'Declared evidence missing: '+key)
        if n is not None: require(p.stat().st_size == n, 'Declared payload byte count changed: '+key)
        if key in self.verified:
            if direct and raw: self.direct_raw[key]=sha
            return
        if not direct and (raw or p.stat().st_size > 16*1024*1024):
            self.inherited[key] = dict(sha256=sha, verification='inherited_producer_declaration_not_rehashed',
                                       kind='raw_rows_arrays_or_weights' if raw else 'large_transitive_payload')
            return
        require(raw or p.suffix in TEXT_SUFFIXES or p.suffix == '' or p.name.endswith('.lock'), 'Unknown evidence file type: '+key)
        if key not in self.verified:
            require(digest(p) == sha, 'Changed sealed payload: '+key); self.verified[key] = sha
            self.inherited.pop(key,None)
        if direct and raw: self.direct_raw[key] = sha

    def mapping(self, values, directory, *, direct=False):
        require(isinstance(values,dict), 'Unknown hash mapping type')
        for name,value in values.items():
            require(isinstance(name,str), 'Non-string evidence path')
            self.pin(name,value,directory,direct=direct)

    def seal(self, directory, filename='COMPLETE.json', *, schema=None, statuses=('PASS',), required=()):
        directory = Path(directory); payload = read(directory/filename)
        require(payload.get('schema') == schema and (schema is not None or 'schema' not in payload) and payload.get('status') in statuses, 'Unexpected seal schema/status: '+str(directory/filename))
        files = payload.get('files_sha256'); require(isinstance(files,dict) and set(required)<=set(files), 'Seal omits required report payloads')
        self.mapping(files,directory,direct=True)
        self.mapping(payload.get('evidence_sha256',{}),directory)
        self.pin(filename,digest(directory/filename),directory,direct=True)
        return payload


def comparison_seal(verifier, directory, *, registry=None, schema=COMPARISON_SCHEMA):
    directory = Path(directory)
    seal = verifier.seal(directory,'COMPLETE',required=('comparison.json','report.md'))
    data = read(directory/'comparison.json')
    require(data.get('schema') == schema and data.get('status') == 'PASS', 'Unknown comparison aggregate schema/status')
    require(seal['resamples'] == data['resamples'] == 1000 and seal['seed'] == data['seed'] == 20261022, 'Comparison statistical recipe changed')
    require(seal['registry_sha256'] == data['registry_sha256'], 'Comparison registry identity differs')
    if registry:
        require(digest(registry) == seal['registry_sha256'], 'Comparison does not bind component registry')
        verifier.pin(str(registry),seal['registry_sha256'],directory)
    verifier.mapping(data.get('evidence_sha256',{}),directory)
    verifier.mapping(data.get('source_sha256',{}),directory)
    return data


def proper_comparison_seal(verifier, directory):
    """The proper-score kernel has a distinct, deliberately legacy seal shape."""
    directory=Path(directory); seal=read(directory/'COMPLETE'); data=read(directory/'comparison.json')
    require('schema' not in seal and seal.get('status')=='PASS' and
            data.get('schema')=='usersim_proper_score_paired_contrasts_v1' and data.get('status')=='PASS', 'Unknown proper-score kernel seal/schema')
    require(seal['recipe']==data['recipe'] and seal['recipe']['seed']==20261022 and seal['recipe']['resamples']==1000 and
            seal['recipe']['registry_sha256']==digest(directory/'registry.json'), 'Proper-score statistical recipe changed')
    verifier.pin(str(directory/'comparison.json'),seal['comparison_sha256'],directory,direct=True)
    verifier.mapping(seal['evidence_sha256'],directory)
    verifier.mapping(data['evidence_sha256'],directory)
    verifier.pin(str(directory/'COMPLETE'),digest(directory/'COMPLETE'),directory)
    return data


def canonical_snapshot(root):
    root=Path(root)
    with (root/'results/exp_res_append.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_SH)
        content=(root/'exp_res.md').read_bytes()
        metadata=read(root/'results/exp_res_consolidation.json')
    return content,metadata


def validate_append(verifier, report, transaction, anchor, root):
    """Audit a historical append without requiring its old outputSHA=currentSHA."""
    report, transaction, root = Path(report).resolve(),Path(transaction).resolve(),Path(root).resolve()
    audit = read(transaction/'audit.json')
    require(audit.get('status')=='PASS' and audit.get('anchor')==anchor and
            audit.get('prior_document_preserved_as_exact_prefix') is True and audit.get('source_report_sha256')==digest(report), 'Append audit is not bound to this report/anchor')
    evidence = audit.get('evidence_sha256'); require(isinstance(evidence,dict) and evidence.get(str(report))==digest(report), 'Append audit lacks exact report evidence')
    verifier.mapping(evidence,transaction)
    canonical=root/'exp_res.md'; content,metadata=canonical_snapshot(root)
    require(metadata.get('status')=='PASS' and Path(metadata['output']).resolve()==canonical and
            metadata['output_sha256']==hash_bytes(content) and metadata['output_bytes']==len(content) and
            metadata['output_lines']==len(content.decode().splitlines()), 'Canonical append metadata is invalid')
    require(metadata['n_sources']==len(metadata['sources']) and metadata.get('source_tables_preserved') is True and
            metadata['source_table_rows']==sum(s['table_rows'] for s in metadata['sources']), 'Canonical historical source accounting differs')
    records=[x for x in metadata.get('appends',[]) if x.get('anchor')==anchor]
    sources=[x for x in metadata['sources'] if x.get('anchor')==anchor]
    require(len(records)==len(sources)==1 and content.count(f'<a id="{anchor}"></a>'.encode())==1, 'Canonical anchor is missing/duplicated')
    entry=records[0]; source=sources[0]; start,end=entry['append_start_byte'],entry['append_end_byte']
    require(isinstance(start,int) and isinstance(end,int) and 0<=start<end<=len(content), 'Invalid append byte boundaries')
    require(entry['evidence_sha256']==evidence and entry['source_report_sha256']==digest(report) and
            entry.get('prior_document_preserved_as_exact_prefix') is True and entry['prior_output_bytes']==start and
            entry['prior_output_sha256']==hash_bytes(content[:start]) and entry['append_sha256']==hash_bytes(content[start:end]), 'Append audit/metadata/prefix/slice mismatch')
    require((root/source['path']).resolve()==report and source['source_sha256']==digest(report) and
            source['source_bytes']==report.stat().st_size, 'Canonical source entry differs')
    from append_external_report import render
    section=content[start:end].decode()
    prefix=f'\n\n---\n\n<a id="{anchor}"></a>\n\n## '
    require(section.startswith(prefix) and '\n\n' in section[len(prefix):], 'Unexpected canonical appendix format')
    title=section[len(prefix):].split('\n\n',1)[0]
    expected,body,_=render(report,root,title,anchor)
    require(content[start:end]==expected and source['body_sha256']==hash_bytes(body.encode()) and
            source['body_lines']==len(body.splitlines()) and source['table_rows']==sum(line.lstrip().startswith('|') for line in body.splitlines()),
            'Canonical appendix body is not the frozen rendering of its source report')
    allowed_ends={r['append_end_byte'] for r in metadata['appends'] if isinstance(r.get('append_end_byte'),int) and end<=r['append_end_byte']<=len(content)}
    if audit.get('already_appended') is False: allowed_ends={end}
    require(type(audit.get('already_appended')) is bool and any(hash_bytes(content[:n])==audit.get('output_sha256') for n in allowed_ends),
            'Append audit outputSHA is not a valid historical canonical checkpoint')
    if (transaction/'plan.json').exists():
        plan=read(transaction/'plan.json')
        require(plan['anchor']==anchor and plan['evidence_sha256']==evidence and plan['append_sha256']==entry['append_sha256'] and
                plan['prior_output_sha256']==entry['prior_output_sha256'] and plan['prior_output_bytes']==start, 'Append transaction plan differs')
        verifier.pin(str(transaction/'plan.json'),digest(transaction/'plan.json'),transaction)
        appendix=transaction/'appendix.md'
        verifier.pin(str(appendix),entry['append_sha256'],transaction)
        require(appendix.read_bytes()==content[start:end], 'Stored appendix differs from canonical slice')
        previous=transaction/'previous_metadata.json'; verifier.pin(str(previous),plan['prior_metadata_sha256'],transaction)
        old=read(previous); new=plan['new_metadata']
        require(new['sources'][:-1]==old['sources'] and new['appends'][:-1]==old.get('appends',[]) and
                metadata['sources'][:len(new['sources'])]==new['sources'] and
                metadata['appends'][:len(new['appends'])]==new['appends'], 'Historical metadata prefix changed')
    verifier.pin(str(transaction/'audit.json'),digest(transaction/'audit.json'),transaction)
    return dict(anchor=anchor, report_sha256=digest(report), audit_sha256=digest(transaction/'audit.json'),
                canonical_append_slice_sha256=entry['append_sha256'], historical_prefix_verified=True)


def validate_registry_availability(spec,seal,registry,directory):
    key=spec['key'];directory=Path(directory)
    plan_name='preregistration.json' if key=='parent_weights' else 'plan.json';plan=read(directory/plan_name)
    require(registry['predeclared_plan_sha256']==digest(directory/plan_name), 'Registry does not bind sealed predeclaration')
    records=registry['entries'];keys=[r['key'] for r in records]
    require(len(keys)==len(set(keys)), 'Duplicate accepted registry model key')
    if key=='parent_weights':
        expected={r['key'] for r in plan['entries']}
        require(expected=={'usermirrorer_direct','qwen25_parent_direct','usermirrorer_reasoning','qwen25_parent_reasoning'} and set(keys)==expected,
                'Parent registry omits/adds preregistered arm')
        return
    availability=read(directory/'availability.json')
    require(availability.get('schema')==spec['schema']+'_availability', 'Unknown component availability schema')
    models=availability['models'];declared=plan['models'] if key=='source_matched' else plan['entries']
    expected={r['key'] for r in declared}
    require(set(models)==expected and len(expected)==(7 if key=='source_matched' else 12), 'Availability omits predeclared model')
    require(all(type(v.get('available')) is bool for v in models.values()), 'Unknown availability value')
    accepted={k for k,v in models.items() if v['available']}
    if key=='source_matched':
        registry_expected={model['key']+'_'+domain if model['kind']=='native' else model['key']
                           for model in declared if model['key'] in accepted for domain in model['domains']}
    else: registry_expected=accepted
    require(set(keys)==registry_expected and seal['eligible_models']==len(accepted), 'Accepted registry differs from explicit model availability')
    if seal['status']=='PASS':
        require(accepted==expected and all(s['terminal'] and s['status']=='PASS' for s in map(controller_snapshot,spec['controllers'])),
                'PASS component has missing models or a nonPASS upstream controller')
    elif seal['status']=='FAIL': require(not keys,'FAIL component unexpectedly contains eligible comparisons')


def validate_source_recovery(verifier, directory, base):
    directory=Path(directory); base=Path(base); reg=read(directory/'recovery_registration.json'); plan=read(directory/'plan.json')
    require(reg.get('schema')=='usersim_source_main_cpu_recovery_registration_v1' and reg.get('status')=='PASS', 'Missing registered source recoveryV2')
    require(directory==base/'runs/source_main_supplement_recovery_v2' and
            reg['replacement_native_plan']==str(base/'runs/campaign/source_native_plan_v2.json') and
            reg['replacement_controller']==str(base/'runs/campaign/source_native_execution_v2'), 'Wrong effective source recovery path')
    require(plan['recovery_registration']==dict(path=str(directory/'recovery_registration.json'),sha256=digest(directory/'recovery_registration.json')) and
            plan['controllers']['native']['directory']==reg['replacement_controller'] and plan['controllers']['native']['plan_path']==reg['replacement_native_plan'], 'Source plan does not bind recovery registration')
    require(reg['all_gpu_attempts_absent_before_repair'] is True and reg['models_and_uids_and_checkpoint_choices_unchanged'] is True and
            reg['no_new_test_scores_used_for_repair'] is True and reg['recipe_equality']['gpu_commands_and_environments_bitidentical'] is True, 'Source repair changed experiment semantics')
    old=read(Path(reg['previous_supplement_directory'])/'plan.json'); oldspec=old['controllers']['native']
    require(digest(Path(reg['previous_supplement_directory'])/'plan.json')==reg['previous_supplement_plan_sha256'], 'Old source predeclaration changed')
    before=read(oldspec['plan_path']); after=read(reg['replacement_native_plan'])
    require(oldspec['directory']==reg['previous_failed_controller'] and oldspec['plan_sha256']==digest(oldspec['plan_path']), 'Previous source producer identity differs')
    def gpu(p):
        result={s['key']:{k:s.get(k) for k in ('resource','argv','env','workdir')} for s in p['stages'] if s['resource']=='gpu'}
        require(len(result)==15, 'Source recovery must preserve all15 GPU recipes'); return result
    require(gpu(before)==gpu(after), 'Source recovery GPU recipe differs')
    require(digest(reg['replacement_native_plan'])==reg['replacement_native_plan_sha256'], 'Replacement source plan changed')
    state=read(Path(reg['previous_failed_controller'])/'status.json'); stopped=read(Path(reg['previous_failed_controller'])/'STOPPED_FOR_AUDIT_FIX.json')
    require(state['plan_sha256']==oldspec['plan_sha256'] and state['stages']['verify_compiled_cohort']['status']=='FAIL' and stopped['all_gpu_attempts_absent'] is True and
            all(not state['stages'][key].get('attempts') for key in gpu(before)), 'Missing actual pre-GPU failure proof')
    auditdir=Path(reg['replacement_cpu_audit']); audit=read(auditdir/'audit.json'); seal=read(auditdir/'COMPLETE.json')
    require(audit.get('status')=='PASS' and audit.get('test_labels_read') is False and audit.get('n_rows')==30000 and
            seal.get('status')=='PASS' and seal['audit_sha256']==digest(auditdir/'audit.json')==reg['replacement_cpu_audit_sha256'], 'Source recovery CPU audit incomplete')
    verifier.mapping(reg['evidence_sha256'],directory)
    for p in (directory/'recovery_registration.json',directory/'plan.json',auditdir/'COMPLETE.json'):
        verifier.pin(str(p),digest(p),directory)


def validate_generic_coverage(summary,directory):
    directory=Path(directory).resolve();parent=directory.parent
    counts={'amazon_industrial':4533,'amazon_games':6142,'amazon_office':4866}
    models={'tiger','decider_sft4375','decider_joint_rl4','qwen3_reranker_06b','bge_reranker_v2_m3'}
    controls={'qwen3_reranker_06b','bge_reranker_v2_m3'}
    require(summary['plan_sha256']==digest(parent/'plan.json'), 'Generic summary does not bind the registered plan')
    expected={(d,v,model) for d in counts for v in ('A','C') for model in models}
    rows=summary['rows'];keys=[(r['domain'],r['variant'],r['model']) for r in rows]
    require(len(keys)==len(expected) and set(keys)==expected and all(r['n']==counts[r['domain']] for r in rows),
            'Generic summary must have the unique fixed5model Cartesian and exact cohort denominators')
    paths={str(parent/'metrics'/model/d/v/'metrics.json'):(model,d,v)
           for model in controls for d in counts for v in ('A','C')}
    actual={str(Path(p).resolve()) for p in summary['metrics_evidence']}
    require(actual==set(paths), 'Generic summary omits/adds a fixed model/domain/variant metric path')
    for name,(model,domain,variant) in paths.items():
        data=read(name)
        require(data.get('schema')=='generic_fixed_tiger_comparison_v1' and data.get('status')=='PASS' and
                data['domain']==domain and data['variant']==variant and data['split']=='test' and
                data['generic_control']==model and data['n_questions']==counts[domain] and data['metric_unit']=='author_sid_exact_match' and data['pool_recall_invariant'] is True,
                'Generic metric path/model/cohort identity or full denominator differs')


def deep_component(spec, verifier, base, root):
    directory=Path(spec['directory']); key=spec['key']
    seal=verifier.seal(directory,spec['marker'],schema=spec['schema'],statuses=spec['statuses'],required=required_payloads(key))
    if spec['append_flag']:
        require(seal.get(spec['append_flag']) is True, 'Component finalized without its required canonical append: '+key)
        require('append_transaction/audit.json' in seal['files_sha256'], 'Component final seal omits append audit')
    result=dict(key=key,title=spec['title'],scientific_status=seal['status'], report=str(directory/'report.md'),
                marker=str(directory/spec['marker']),marker_sha256=digest(directory/spec['marker']), overview={})
    if key in ('primary','source_matched','parent_weights'):
        registry=read(directory/'registry.json'); require(registry.get('schema')=='baseline_comparison_registry_v1', 'Unknown accepted model registry')
        validate_registry_availability(spec,seal,registry,directory)
        if registry['entries']:
            comparison_seal(verifier,directory/'comparison',registry=directory/'registry.json')
            if key != 'source_matched': comparison_seal(verifier,directory/'exclude_known_event_overlap/comparison')
        else:
            require(seal['status']=='FAIL' and key!='parent_weights', 'Empty accepted registry cannot be a successful comparison')
        if key=='primary':
            require(seal['predeclared_models']==12 and seal['eligible_models']==len(registry['entries']), 'Primary registry count differs')
            result['overview']=dict(predeclared_models=12,eligible_models=seal['eligible_models'],ood_questions=31695,mind_diagnostic_questions=3999)
        elif key=='source_matched':
            validate_source_recovery(verifier,directory,Path(base))
            require(seal['registered_models']==7 and seal['source_questions']==30000, 'Matched source cohort/model count differs')
            result['overview']=dict(registered_models=7,source_questions=30000,kuaisar=20000,movielens_balanced=10000,effective_revision='cpu-audit-recovery-v2')
        else:
            require(seal['rows_per_arm']==31695 and seal['arms']==len(registry['entries'])==4, 'Parent contrast incomplete')
            result['overview']=dict(arms=4,rows_per_arm=31695,mind_diagnostic_questions=3999,contrast='same UM prompt/tokenizer/arm budget; weights differ')
    elif key=='proper_scores':
        outcomes=read(directory/'branch_outcomes.json'); require(set(outcomes)=={'primary','parent_weight_contrast'}, 'Missing declared proper-score branch')
        for branch,record in outcomes.items():
            require(record.get('status') in ('PASS','PARTIAL','BLOCKED'), 'Unknown probability branch state')
            if record['status']=='BLOCKED':
                require(seal['status']!='PASS', 'Blocked proper-score branch upgraded toPASS'); continue
            branchseal=verifier.seal(directory/branch,'BRANCH_COMPLETE.json',schema=spec['schema']+'_branch',statuses=('PASS','PARTIAL'),required=('comparison.json','COMPLETE','report.md','registry.json','availability.json'))
            require(branchseal==record and branchseal['branch']==branch, 'Probability branch outcome/seal differs')
            proper_comparison_seal(verifier,directory/branch)
            verifier.mapping(branchseal.get('producer_evidence_sha256',{}),directory/branch)
            if record['status']=='PARTIAL': require(seal['status']!='PASS', 'Scientific branchPARTIAL upgraded by outer report')
        result['overview']=dict(branch_status={k:v['status'] for k,v in outcomes.items()},resamples=1000,seed=20261022,whole_user_paired=True)
    elif key=='generic_rerank':
        summary=read(directory/'summary.json')
        require(summary.get('schema')=='generic_fixed_tiger_final_report_v1' and summary.get('status')=='PASS', 'Unknown generic rerank report schema')
        validate_generic_coverage(summary,directory)
        evidence=summary['metrics_evidence']; require(len(evidence)==12, 'Generic rerank must retain all12 metric cohorts')
        for name,proof in evidence.items():
            require(isinstance(proof,dict) and set(proof)=={'sha256','complete_sha256'}, 'Unknown rerank metric evidence mapping')
            verifier.pin(name,proof['sha256'],directory); p=Path(name); verifier.pin(str(p.parent/'COMPLETE'),proof['complete_sha256'],directory)
            metricseal=read(p.parent/'COMPLETE'); require(metricseal['status']=='PASS' and metricseal['files_sha256']['metrics.json']==proof['sha256'], 'Generic score marker mismatch')
        rows=summary['rows']
        gaps=[dict(domain=r['domain'],variant=r['variant'],model=r['model']) for r in rows if r['ndcg_at_10'] is None]
        if gaps: result['scientific_status']='PARTIAL'
        result['overview']=dict(metric_cohorts=12,query_cohorts=6,questions_per_variant=15541,unavailable_comparators=gaps,metric_unit='author_sid_group')
        appseal=read(directory.parent/'report_append/COMPLETE.json')
        require(appseal['status']=='PASS' and appseal['audit_sha256']==digest(directory.parent/'report_append/audit.json') and
                appseal['source_report_sha256']==digest(directory/'report.md') and appseal['prior_document_preserved_as_exact_prefix'] is True, 'Generic rerank append execution is unbound')
        verifier.pin(str(directory.parent/'report_append/COMPLETE.json'),digest(directory.parent/'report_append/COMPLETE.json'),directory)
    elif key=='matched_ce':
        data=read(directory/'comparison.json'); require(data.get('schema')==spec['schema'] and data.get('status')==seal['status'] and set(data['epochs'])=={'1','2','3','4'}, 'CE report is missing fixed epochs/status')
        counts={'amazon_industrial':{'validation':4532,'test':4533},'amazon_games':{'validation':6142,'test':6142},'amazon_office':{'validation':4866,'test':4866}}
        expected={(d,v,s) for d in counts for v in ('A','C') for s in ('validation','test')}
        for epoch in range(1,5):
            folder=directory.parent/f'epoch_evaluations/epoch{epoch}'
            barrier=verifier.seal(folder,schema='matched_ce_epoch_evaluations_complete_v1',required=('metrics_index.json',)); idx=read(folder/'metrics_index.json')
            require(idx.get('schema')=='matched_ce_epoch_evaluation_index_v1' and idx['status']=='PASS' and idx['epoch']==barrier['epoch']==epoch, 'CE barrier epoch differs')
            progress=idx['checkpoint']['progress']
            require(progress['update']==2590*epoch and progress['questions_seen']==124316*epoch and progress['epoch_endpoint'] is True, 'CE checkpoint budget differs')
            tiger=idx['tiger']; require(len(tiger)==12 and {(r['domain'],r['variant'],r['split']) for r in tiger}==expected and
                    all(r['n_questions']==counts[r['domain']][r['split']] for r in tiger) and sum(r['n_questions'] for r in tiger)==62162, 'CE TIGER cohort denominator differs')
            require(idx['ood']['metrics']['n_questions']==31695, 'CE OOD denominator differs')
            require(idx['plan']['path']==str(Path(base)/'runs/campaign/joint_ce_control_plan_v2.json') and
                    idx['plan']['sha256']==digest(idx['plan']['path']), 'CE epoch uses another campaign plan')
            verifier.mapping(idx['source_sha256'],folder)
            verifier.pin(str(Path(idx['checkpoint']['path'])/'COMPLETE'),idx['checkpoint']['complete_sha256'],folder)
            for entry in [idx['ood']['metrics']]+[r[k] for r in tiger for k in ('metrics','complete')]:
                verifier.pin(entry['path'],entry['sha256'],folder)
        execution=verifier.seal(directory.parent/'final_report_execution',schema='matched_ce_final_report_execution_v1',required=('report_execution.json',))
        require(execution.get('schema')=='matched_ce_final_report_execution_v1' and execution.get('status')=='PASS' and
                execution['scientific_report_status']==seal['status'], 'CE execution incorrectly upgrades scientific status')
        execution_payload=read(directory.parent/'final_report_execution/report_execution.json')
        require(execution_payload.get('schema')=='matched_ce_final_report_execution_v1' and execution_payload.get('status')=='PASS' and
                execution_payload['scientific_partial_status_preserved'] is True and execution_payload['scientific_report_status']==seal['status'] and
                execution_payload['report_complete']==dict(path=str(directory/'COMPLETE.json'),sha256=digest(directory/'COMPLETE.json')) and
                execution_payload['safeappend_audit']==dict(path=str(directory/'append_transaction/audit.json'),sha256=digest(directory/'append_transaction/audit.json')),
                'CE execution evidence does not bind the scientific report')
        verifier.pin(str(directory.parent/'final_report_execution/COMPLETE.json'),digest(directory.parent/'final_report_execution/COMPLETE.json'),directory)
        result['overview']=dict(epochs=[1,2,3,4],ood_per_epoch=31695,tiger_query_cohorts_per_epoch=62162,status_source='scientific report, never execution PASS')
    result['append_audit']=validate_append(verifier,directory/'report.md',directory/spec['append'],spec['anchor'],root)
    return result


def supplementary(verifier,base):
    r=Path(base)/'runs'; history=r/'comparison_history'; comp=comparison_seal(verifier,history)
    cfg=read(r/'history_priors_v2/run_config.json'); seal=read(r/'history_priors_v2/COMPLETE')
    require(set(seal)=={'run_config_sha256','metrics_sha256','prediction_seal_sha256'} and cfg.get('implementation_revision')=='logged_long_view_v2' and cfg.get('alpha')==1 and cfg.get('alpha_fit') is False, 'History prior is not frozenV2')
    for name,key in [('run_config.json','run_config_sha256'),('metrics.json','metrics_sha256'),('PREDICTIONS_COMPLETE','prediction_seal_sha256')]:
        verifier.pin(str(r/'history_priors_v2'/name),seal[key],history)
    entries=comp['entries']; entryvalues=list(entries.values()) if isinstance(entries,dict) else entries
    require(len(entryvalues)==24 and any(x.get('domain')=='mind' and x.get('rows')==4000 for x in cfg['unsupported']), 'History comparison coverage/MIND NA changed')
    inherited=json.dumps(comp.get('evidence_sha256',{}))
    require('history_priors_v2/' in inherited, 'History comparison does not bindV2 evidence')
    invdir=r/'secondary_existing_results'
    verifier.seal(invdir,schema='existing_joint_rl4_secondary_results_inventory_seal_v1',required=('inventory.json','report.md'))
    inv=read(invdir/'inventory.json'); completion=inv['completion']
    require(inv.get('schema')=='existing_joint_rl4_secondary_results_inventory_v1' and inv['status']=='COMPLETE_READ_ONLY_INVENTORY_WITH_EXPLICIT_COMPARISON_GAPS' and
            completion['joint_rl4_complete']==36 and completion['same_cohort_sft_complete']==6 and completion['same_cohort_sft_not_found']==30 and
            inv['no_cross_panel_differences_computed'] is True, 'Existing rerank inventory coverage/units changed')
    for item in inv['pinned_evidence']:
        require(isinstance(item,dict) and set(item)=={'path','sha256','bytes'}, 'Unknown inventory evidence record')
        verifier.pin(item['path'],dict(sha256=item['sha256'],bytes=item['bytes']),invdir)
    audit=read(r/'audits/source_sampling_semantics.json')
    require(audit.get('schema')=='source_sampling_semantics_audit_v1' and audit.get('status')=='ISSUES_FOUND' and
            audit['cohorts']['movielens_full10000_and_matched10000']['class_counts']==[1000]*10 and
            audit['cohorts']['movielens_full10000_and_matched10000']['population_natural'] is False, 'Missing source sampling erratum')
    return dict(history_prior=dict(status='PASS',comparison=str(history/'report.md'),implementation_revision='logged_long_view_v2',mind='NA',supported_domains=6),
                existing_rerank=dict(status='PARTIAL',report=str(invdir/'report.md'),joint_cohorts=36,same_pool_sft=6,actual_item_sft_missing=30),
                source_sampling_erratum=dict(path=str(r/'audits/source_sampling_semantics.json'),sha256=digest(r/'audits/source_sampling_semantics.json')),
                method_catalog=dict(json=str(r/'final_story_preparation/method_catalog.json'),report=str(r/'final_story_preparation/method_catalog.md')))


def report_text(index):
    lines=['# 用户模拟器与推荐重排：最终跨实验汇总','',
           f"六项预声明范围的科学状态：**{index['planned_scope_status']}**；历史比较覆盖：**{index['historical_comparison_coverage']}**。六项报告已封存并完成本次证据验证，不代表所有历史对照齐全。所有固定arm、epoch和NA均保留，不重新评分、拟合、重采样或按测试结果选择。",'',
           '这是索引式统一入口，不是新独立评分或完整的学术数值论证。主线关注：长历史条件下能否输出跨域离散行为/评分概率，以及概率fidelity与泛化边界。副线关注：同一用户表征能否改善冻结候选池内的推荐排序。完整指标表沿用下列已经封存的原报告；最终效果论证需要依据完整指标逐项撰写。','',
           '|范围|科学状态|口径与全量结果|','|---|---|---|']
    for c in index['components']:
        overview=json.dumps(c['overview'],ensure_ascii=False,separators=(',',':'))
        lines.append(f"|{c['title']}|{c['scientific_status']}|[完整表]({c['report']})；`{overview}`|")
    s=index['supplementary']; lines += ['',
        f"历史经验先验：[六域对照]({s['history_prior']['comparison']})，MIND为真实NA。",
        f"既有重排：[SID-group与actual-item分表]({s['existing_rerank']['report']})；36个joint结果齐全，30个actual-item池的同池SFT缺失仍为NA。",
        f"方法与来源：[目录]({s['method_catalog']['report']})；采样解释以[独立更正]({s['source_sampling_erratum']['path']})为准。",'',
        '## 解释与限制','']
    lines += ['- '+text for text in SCIENCE_BOUNDARIES]
    lines += ['', '## 证据验证范围','',
        '只在六项报告均终态后执行一次深验证：逐一核对最终seal直接声明的所有files_sha256及相关追加事务；若直接文件为原始leaf，仅流式读取bytes求SHA，不解码。小型transitive元数据也核对；原始labels/predictions/arrays/weights及大型transitive证据保留producer声明与seal绑定，未声称独立重新验证全部原始数据。等待轮询只读小型状态与既有准备凭据。',
        f"本次核对文件{len(index['verification']['verified_sha256'])}项；继承原始/大型证据{len(index['verification']['inherited_evidence'])}项。不打开任何label/prediction进行解析，不计算新指标或CI。",'']
    return '\n'.join(lines)


def status(out):
    out=Path(out); recipe=verify_recipe(out)
    snapshots=[inspect_component(spec) for spec in recipe['components']]
    missing=[r['key'] for r in snapshots if not r['terminal']]
    recovery=[r['key'] for r in snapshots if r['status']=='NEEDS_RECOVERY']
    result=dict(schema=SCHEMA+'_status',status='NEEDS_RECOVERY' if recovery else 'WAITING' if missing else 'READY',
                at=now(),recipe_sha256=digest(out/'recipe.json'),waiting_for=missing,needs_recovery=recovery,components=snapshots,
                no_scoring_or_selection=True,deep_verification_performed=False)
    atomic(out/'STATUS.json',result)
    if missing: atomic(out/'WAITING.json',result)
    return recipe,result


def finalize(out, *, append=False):
    out=Path(out).resolve(); recipe,state=status(out)
    if (out/'COMPLETE.json').exists():
        seal=read(out/'COMPLETE.json')
        require(seal.get('schema')==SCHEMA and seal.get('status') in ('PASS','PARTIAL') and seal['recipe_sha256']==digest(out/'recipe.json'), 'Unknown/changed final masterseal')
        verifier=Verifier(recipe['base'],recipe['canonical_root']); verifier.seal(out,schema=SCHEMA,statuses=('PASS','PARTIAL'),required=('report.md','index.json','recipe.json','PREPARED.json','append_transaction/audit.json'))
        for key,spec in zip(state['components'],recipe['components']):
            require(seal['component_seals_sha256'].get(spec['key'])==key.get('marker_sha256'), 'Completed component seal changed')
        for spec in recipe['components']:
            deep_component(spec,verifier,recipe['base'],recipe['canonical_root'])
        supplementary(verifier,recipe['base'])
        validate_append(verifier,out/'report.md',out/'append_transaction',ANCHOR,recipe['canonical_root'])
        return seal
    if state['status']!='READY': return state
    verifier=Verifier(recipe['base'],recipe['canonical_root'])
    details=[deep_component(spec,verifier,recipe['base'],recipe['canonical_root']) for spec in recipe['components']]
    supplements=supplementary(verifier,recipe['base'])
    scientific='PARTIAL' if any(x['scientific_status']!='PASS' for x in details) else 'PASS'
    historical='PARTIAL' if supplements['existing_rerank']['actual_item_sft_missing'] else 'PASS'
    index=dict(schema=SCHEMA,status=scientific,planned_scope_status=scientific,historical_comparison_coverage=historical,
               completion_scope='All six preregistered reports verified; historical missing comparisons are not newly required experiments',
               recipe_sha256=digest(out/'recipe.json'),components=details,supplementary=supplements,
               no_new_scoring=True,no_test_selection=True,scientific_boundaries=list(SCIENCE_BOUNDARIES),
               verification=dict(verified_sha256=verifier.verified,inherited_evidence=verifier.inherited,
                                 direct_raw_stream_sha256=verifier.direct_raw,raw_rows_decoded=0,transitive_raw_independently_rehashed=False))
    stable(out/'index.json',index); text=report_text(index)
    if (out/'report.md').exists(): require((out/'report.md').read_text()==text,'Changed final master report')
    else: (out/'report.md').write_text(text)
    if not append:
        review=dict(schema=SCHEMA+'_review',status='REVIEW_READY',scientific_status=scientific,planned_scope_status=scientific,historical_comparison_coverage=historical,recipe_sha256=digest(out/'recipe.json'),
                    files_sha256={n:digest(out/n) for n in ('index.json','report.md')},canonical_append_performed=False)
        stable(out/'REVIEW_READY.json',review); return review
    from append_external_report import append_report
    evidence={str(out/n):digest(out/n) for n in ('recipe.json','PREPARED.json','index.json','report.md')}
    evidence.update({str(Path(spec['directory'])/spec['marker']):digest(Path(spec['directory'])/spec['marker']) for spec in recipe['components']})
    for rel in ('comparison_history/COMPLETE','secondary_existing_results/COMPLETE.json','audits/source_sampling_semantics.json'):
        p=Path(recipe['base'])/'runs'/rel; evidence[str(p)]=digest(p)
    append_report(out/'report.md',ANCHOR,TITLE,evidence,out/'append_transaction',root=recipe['canonical_root'],allowed_base=recipe['base'])
    validate_append(Verifier(recipe['base'],recipe['canonical_root']),out/'report.md',out/'append_transaction',ANCHOR,recipe['canonical_root'])
    result=dict(schema=SCHEMA,status=scientific,planned_scope_status=scientific,historical_comparison_coverage=historical,
                recipe_sha256=digest(out/'recipe.json'),appended_to_exp_res=True,
                component_seals_sha256={r['key']:r['marker_sha256'] for r in details},
                files_sha256={n:digest(out/n) for n in ('recipe.json','PREPARED.json','index.json','report.md','append_transaction/audit.json')},
                evidence_sha256=evidence,no_new_scoring=True,no_test_selection=True)
    stable(out/'COMPLETE.json',result); return result


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('mode',choices=('prepare','status','finalize','watch'))
    p.add_argument('--base',type=Path,default=BASE); p.add_argument('--out',type=Path); p.add_argument('--append',action='store_true')
    p.add_argument('--poll-seconds',type=float,default=30); a=p.parse_args(argv)
    out=(a.out or a.base/'runs/final_stories').resolve()
    require(0<a.poll_seconds<=30,'Polling interval must be at most30 seconds')
    if a.mode=='prepare':
        prepare(a.base,out); print(json.dumps({'status':'PREPARED','out':str(out)})); return 0
    require(out.is_dir(),'Prepare the immutable master recipe first')
    with (out/'master.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            try: result=status(out)[1] if a.mode=='status' else finalize(out,append=a.append)
            except Exception as exc:
                atomic(out/'ERROR.json',dict(schema=SCHEMA+'_error',status='FAIL',at=now(),type=type(exc).__name__,message=str(exc)))
                raise
            print(json.dumps({k:result[k] for k in ('status','scientific_status','waiting_for','needs_recovery') if k in result}),flush=True)
            if a.mode!='watch' or result['status']!='WAITING': return 1 if result['status']=='NEEDS_RECOVERY' else 0
            time.sleep(a.poll_seconds)


if __name__=='__main__':
    raise SystemExit(main())
