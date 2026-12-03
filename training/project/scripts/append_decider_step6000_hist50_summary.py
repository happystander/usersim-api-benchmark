#!/usr/bin/env python3
"""Render a completed step6000 appendix in memory; does not write any report."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def append_completed_section(lines, root, report_parent, heading='## 18. 2026-09-30：相同长历史三域测试，Stage2 step 6000 与历史对照'):
    """Return False while incomplete; append only audited, sealed full results."""
    root, report_parent = Path(root).resolve(), Path(report_parent).resolve()
    campaign = root / 'runs/decider_stage2_step6000_hist50_ood_20260930'
    stem = root / 'results/decider_stage2_step6000_hist50_ood'
    paths = [stem.with_suffix('.md'), stem.with_suffix('.json')]
    paths += [campaign / name for name in ('report.md', 'comparison.json', 'paired_audit.json', 'campaign.json',
                                         'EVALUATION_COMPLETE', 'COMPLETE')]
    if not all(path.is_file() for path in paths):
        return False
    payload, audit, config, evaluated, completed = (read(campaign / name) for name in
        ('comparison.json', 'paired_audit.json', 'campaign.json', 'EVALUATION_COMPLETE', 'COMPLETE'))
    roles = {'base_zero_shot', 'step2000', 'step3000', 'candidate'}
    require(payload == read(stem.with_suffix('.json')) and payload['audit'] == audit
            and audit['status'] == 'PASS' and audit['all_available_models_complete']
            and audit['stage2_evaluation_complete'] and audit['all_paired_identities_equal']
            and not payload.get('self_check_only', False) and payload['candidate_step'] == 6000
            and payload['n_questions'] == audit['n_questions'] == config['n_questions'] == 16495
            and set(payload['models']) == set(audit['models']) == roles
            and all(audit['models'][role]['status'] == 'PASS' and audit['models'][role]['n_questions'] == 16495 for role in roles),
            'Incomplete or inconsistent step6000 final report')
    require(audit['campaign_sha256'] == digest(campaign / 'campaign.json')
            and evaluated['paired_audit_sha256'] == digest(campaign / 'paired_audit.json')
            and evaluated['n_questions_per_model'] == 16495 and evaluated['models'] == config['queue']
            and evaluated['reference_models'] == config['reference_models']
            and completed['evaluation_complete'], 'Step6000 completion provenance differs')
    require(len(config['queue']) == 1 and config['queue'][0]['step'] == 6000
            and config['queue'][0]['role'] == 'candidate', 'Wrong new evaluation model')
    candidate = config['queue'][0]; directory = campaign / candidate['label']
    require(directory.resolve().parent == campaign
            and evaluated['model_complete_sha256'][candidate['label']] == digest(directory / 'COMPLETE')
            == audit['models']['candidate']['complete_sha256'], 'Step6000 suite COMPLETE seal differs')
    markdown = stem.with_suffix('.md').read_text()
    require(markdown == (campaign / 'report.md').read_text(), 'Step6000 Markdown copies differ')
    link = lambda path: os.path.relpath(path, report_parent)
    section = ['', heading, '', markdown.split('\n', 1)[1], '',
        f"[配对审计 PASS]({link(campaign / 'paired_audit.json')})；SHA256：`{digest(campaign / 'paired_audit.json')}`。"
        f"[完整比较 JSON]({link(campaign / 'comparison.json')})。", '']
    if completed.get('training_resumed'):
        proof_path = campaign / 'training_resume_confirmed.json'
        require(proof_path.is_file() and completed['resume_proof_sha256'] == digest(proof_path), 'Training resume proof differs')
        proof = read(proof_path)
        before, after = proof['resume_event']['progress']['update'], proof['first_train_event']['update']
        section += [f"评测后训练已恢复：{proof['confirmed_at']}，GPU {proof['resume_event']['physical_devices']} 从完整 step {before} 断点继续，已确认新训练 step {after}；优化器、调度器、随机状态与数据游标沿用暂停断点。", '']
    provenance = stem.with_name(stem.name + '_plots.json')
    if provenance.is_file():
        source = read(provenance)
        matches = all(source.get('source_files_sha256', {}).get(str(campaign / name)) == digest(campaign / name)
                      for name in ('comparison.json', 'paired_audit.json'))
        if matches:
            for metric, title in [('f1', 'Step 6000 与历史对照的各评分档 F1'), ('correlations', '四模型期望评分 Pearson 与 Spearman')]:
                path = stem.with_name(stem.name + '_' + metric + '.png')
                if path.is_file() and source.get('output_files_sha256', {}).get(str(path)) == digest(path):
                    section += [f'![{title}]({link(path)})', '']
    lines.extend(section)
    return True
