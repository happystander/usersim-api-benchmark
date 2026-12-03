#!/usr/bin/env python3
"""Append a completed, audited Qwen report to exp_res.md without rewriting history.

Importing this module is read-only. Only an explicit CLI invocation writes the
canonical document. Its existing bytes are preserved, including crash recovery.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
ANCHOR = 'qwen-hist50-20260930'
SOURCE = 'results/qwen_hist50_ood.md'
QWEN_KEYS = {'qwen25_7b_instruct', 'qwen3_8b_base'}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def bytes_sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def atomic_json(path, value):
    path = Path(path); temporary = path.with_name(path.name + f'.tmp.{os.getpid()}')
    with temporary.open('w') as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n'); handle.flush(); os.fsync(handle.fileno())
    temporary.replace(path)


def sealed_sources(root, campaign):
    source = root / SOURCE
    completed = read(campaign / 'COMPLETE')
    config, audit, comparison = (read(campaign / name) for name in ('campaign.json', 'paired_audit.json', 'comparison.json'))
    require(set(completed['models']) == QWEN_KEYS and completed['n_questions_per_model'] == 16495,
            'Both full Qwen evaluations must be complete')
    require(completed['report_sha256'] == digest(campaign / 'report.md') == digest(source)
            and completed['comparison_sha256'] == digest(campaign / 'comparison.json')
            == digest(root / 'results/qwen_hist50_ood.json'), 'Report copies or campaign completion SHA disagree')
    require(audit['status'] == 'PASS' and audit['all_available_models_complete'] is True
            and audit['all_paired_identities_GT_source_native_inputs_equal'] is True
            and comparison['audit'] == audit and comparison.get('self_check_only') is False
            and comparison['n_questions'] == audit['n_questions'] == config['n_questions'] == 16495
            and Path(comparison['campaign']).resolve() == campaign
            and audit['campaign_sha256'] == digest(campaign / 'campaign.json'), 'Full formal paired Qwen audit has not passed')
    require(set(audit['models']) == QWEN_KEYS, 'Missing a Qwen model audit')
    evidence = {str(campaign / name): digest(campaign / name)
                for name in ('COMPLETE', 'campaign.json', 'comparison.json', 'paired_audit.json', 'report.md')}
    evidence[str(source)] = digest(source)
    evidence[str(root / 'results/qwen_hist50_ood.json')] = digest(root / 'results/qwen_hist50_ood.json')
    for key, proof in audit['models'].items():
        require(proof['status'] == 'PASS' and proof['n_questions'] == 16495, 'A Qwen suite is incomplete')
        directory = Path(proof['directory']).resolve()
        require(directory.parent == campaign, 'Qwen suite is outside its campaign')
        require(digest(directory / 'COMPLETE') == proof['complete_sha256'], 'Qwen suite COMPLETE changed after reporting')
        marker = read(directory / 'COMPLETE')
        require(marker['status'] == 'PASS' and marker['n_questions'] == 16495, 'Qwen suite is not full')
        evidence[str(directory / 'COMPLETE')] = digest(directory / 'COMPLETE')
        for name, expected in marker['files_sha256'].items():
            path = (directory / name).resolve()
            require(path.is_relative_to(directory) and digest(path) == expected, 'A sealed Qwen result file changed after reporting')
            evidence[str(path)] = expected
    plot = root / 'results/qwen_hist50_ood_comparison.png'
    plot_proof = root / 'results/qwen_hist50_ood_comparison_plots.json'
    plot_selected = False
    if plot.is_file() and plot_proof.is_file() and audit.get('all_qwen_parses_valid') is True:
        proof = read(plot_proof)
        plot_selected = (proof.get('status') == 'PASS' and proof.get('n_questions') == 16495
                         and proof.get('all_qwen_parses_valid') is True
                         and proof.get('output_files_sha256', {}).get(str(plot)) == digest(plot)
                         and all(proof.get('source_files_sha256', {}).get(str(campaign / name)) == digest(campaign / name)
                                 for name in ('comparison.json', 'paired_audit.json', 'campaign.json', 'COMPLETE')))
        if plot_selected:
            evidence[str(plot)] = digest(plot); evidence[str(plot_proof)] = digest(plot_proof)
    return source, evidence, plot if plot_selected else None


def render_body(source, root):
    """Retain the entire source, demoting headings and rebasing local links."""
    original = source.read_text(); lines = []; fence = None; rebased = []
    pattern = re.compile(r'(!?\[[^\]]*\]\()([^\s)]+)(\))')
    def replace_link(match):
        destination = match.group(2); parsed = urlsplit(destination)
        if parsed.scheme or parsed.netloc or destination.startswith('#'):
            return match.group(0)
        target = Path(parsed.path)
        target = target.resolve() if target.is_absolute() else (source.parent / target).resolve()
        require(target.is_relative_to(root) and target.exists(), 'Source report has a missing or external local link')
        rewritten = os.path.relpath(target, root)
        if parsed.fragment:
            rewritten += '#' + parsed.fragment
        if rewritten != destination:
            rebased.append({'source': SOURCE, 'before': destination, 'after': rewritten})
        return match.group(1) + rewritten + match.group(3)
    for line in original.splitlines(keepends=True):
        marker = re.match(r'^\s*(```+|~~~+)', line)
        if marker:
            kind = marker.group(1)[0]
            if fence is None:
                fence = kind
            elif fence == kind:
                fence = None
            lines.append(line); continue
        if fence is None:
            line = re.sub(r'^(#{1,6})(\s+)', lambda match: '#' * min(6, len(match.group(1)) + 2) + match.group(2), line)
            line = pattern.sub(replace_link, line)
        lines.append(line)
    body = ''.join(lines)
    require(sum(line.lstrip().startswith('|') for line in original.splitlines())
            == sum(line.lstrip().startswith('|') for line in body.splitlines()), 'Source tables were not preserved')
    return body, rebased


def render_appendix(root, campaign, source, plot):
    body, rebased = render_body(source, root)
    relative = lambda path: os.path.relpath(path, root)
    appendix = ('\n\n---\n\n' + f'<a id="{ANCHOR}"></a>\n\n'
        + '## Qwen：固定 hist50 三域生成式评分评测\n\n'
        + '本节追加完整已审计报告；此前实验正文与历史来源记录保持原样。比较使用硬评分：先生成分析（最多512 tokens），再通过五档标签约束输出评分（最多32 tokens）。生成式输出不被解释为原生五档概率。\n\n'
        + body + ('\n' if not body.endswith('\n') else '')
        + f'\n[配对审计 PASS]({relative(campaign / "paired_audit.json")})；[完整比较 JSON]({relative(campaign / "comparison.json")})。\n')
    if plot is not None:
        appendix += f'\n![Qwen 与 Decider 的同样本硬评分比较]({relative(plot)})\n'
    appendix += f'\n本次来源：[{SOURCE}]({SOURCE})；SHA256：`{digest(source)}`。\n'
    return appendix.encode('utf-8'), body, rebased


def verify_metadata(metadata, content, canonical):
    require(metadata['status'] == 'PASS' and Path(metadata['output']).resolve() == canonical
            and metadata['output_sha256'] == bytes_sha(content) and metadata['output_bytes'] == len(content)
            and metadata['output_lines'] == len(content.decode('utf-8').splitlines()), 'Canonical report no longer matches its consolidation metadata')
    require(metadata['n_sources'] == len(metadata['sources'])
            and metadata['source_table_rows'] == sum(s['table_rows'] for s in metadata['sources'])
            and metadata['source_tables_preserved'] is True, 'Historical source metadata is inconsistent')


def verify_evidence(evidence):
    for name, expected in evidence.items():
        require(digest(name) == expected, 'Completed source evidence changed while preparing the append')


def append_report(campaign, root=ROOT):
    root, campaign = Path(root).resolve(), Path(campaign).resolve()
    canonical = root / 'exp_res.md'; metadata_path = root / 'results/exp_res_consolidation.json'
    lock_path = root / 'results/exp_res_append.lock'
    with lock_path.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        source, evidence, plot = sealed_sources(root, campaign)
        current = canonical.read_bytes(); metadata_bytes = metadata_path.read_bytes(); metadata = json.loads(metadata_bytes)
        matches = [s for s in metadata['sources'] if s.get('anchor') == ANCHOR]
        if matches:
            verify_metadata(metadata, current, canonical)
            require(len(matches) == 1 and matches[0]['path'] == SOURCE and matches[0]['source_sha256'] == digest(source),
                    'Existing Qwen anchor is bound to a different report')
            records = [item for item in metadata.get('appends', []) if item.get('anchor') == ANCHOR]
            require(len(records) == 1, 'Existing Qwen source has no unique append proof')
            record = records[0]; start, end = record['append_start_byte'], record['append_end_byte']
            require(bytes_sha(current[:start]) == record['prior_output_sha256']
                    and bytes_sha(current[start:end]) == record['append_sha256']
                    and current.count(f'<a id="{ANCHOR}"></a>'.encode()) == 1,
                    'Existing Qwen appendix or historical prefix changed')
            return {'status': 'PASS', 'already_appended': True, 'anchor': ANCHOR,
                    'output_sha256': bytes_sha(current), 'prior_document_preserved_as_exact_prefix': True}

        plan_path = campaign / 'exp_res_append_plan.json'
        backup_path = campaign / 'exp_res_previous_consolidation.json'
        appendix_path = campaign / 'exp_res_appendix.md'
        if plan_path.exists():
            plan = read(plan_path); appendix = appendix_path.read_bytes()
            require(plan['anchor'] == ANCHOR and plan['source_report_sha256'] == digest(source)
                    and plan['append_sha256'] == bytes_sha(appendix)
                    and plan['prior_metadata_sha256'] == bytes_sha(metadata_bytes) == digest(backup_path),
                    'Interrupted append plan, source or previous metadata changed')
            verify_evidence(plan['evidence_sha256'])
            start = plan['prior_output_bytes']
            require(bytes_sha(current[:start]) == plan['prior_output_sha256']
                    and current[start:] == appendix[:len(current) - start] and len(current) <= start + len(appendix),
                    'Interrupted append tail is not an exact prefix of its planned bytes')
        else:
            verify_metadata(metadata, current, canonical)
            require(f'<a id="{ANCHOR}"></a>'.encode() not in current, 'Untracked Qwen anchor already exists')
            require(not backup_path.exists() and not appendix_path.exists(), 'Untracked previous append backup requires inspection')
            appendix, body, rebased = render_appendix(root, campaign, source, plot)
            added_at = datetime.now().astimezone().isoformat()
            final_content = current + appendix
            entry = {'path': SOURCE, 'source_sha256': digest(source), 'source_bytes': source.stat().st_size,
                     'anchor': ANCHOR, 'table_rows': sum(line.lstrip().startswith('|') for line in body.splitlines()),
                     'body_sha256': bytes_sha(body.encode('utf-8')), 'body_lines': len(body.splitlines()), 'appended_at': added_at}
            record = {'anchor': ANCHOR, 'added_at': added_at, 'prior_output_sha256': bytes_sha(current),
                      'prior_document_preserved_as_exact_prefix': True, 'prior_output_bytes': len(current),
                      'prior_n_sources': metadata['n_sources'], 'source_report_sha256': digest(source),
                      'campaign_complete_sha256': digest(campaign / 'COMPLETE'),
                      'paired_audit_sha256': digest(campaign / 'paired_audit.json'),
                      'comparison_sha256': digest(campaign / 'comparison.json'),
                      'append_start_line': len(current.decode('utf-8').splitlines()) + 1,
                      'append_start_byte': len(current), 'append_end_byte': len(final_content),
                      'append_sha256': bytes_sha(appendix), 'plot_included': plot is not None}
            updated = copy.deepcopy(metadata); updated['sources'].append(entry)
            updated.setdefault('appends', []).append(record)
            updated.update(updated_at=added_at, output_sha256=bytes_sha(final_content), output_bytes=len(final_content),
                           output_lines=len(final_content.decode('utf-8').splitlines()), n_sources=len(updated['sources']),
                           source_table_rows=metadata['source_table_rows'] + entry['table_rows'])
            updated.setdefault('rebased_links', []).extend(rebased)
            local_links = re.findall(r'(!?)\[[^\]]*\]\(([^\s)]+)\)', appendix.decode('utf-8'))
            n_local = n_images = n_internal = 0
            for image, target in local_links:
                parsed = urlsplit(target)
                if target.startswith('#'):
                    n_internal += 1
                elif not parsed.scheme and not parsed.netloc:
                    require((root / parsed.path).exists(), 'Appendix contains a missing local link')
                    n_local += 1; n_images += bool(image)
            for key, delta in (('local_links_checked', n_local), ('image_links_checked', n_images), ('internal_links_checked', n_internal)):
                updated[key] = metadata.get(key, 0) + delta
            plan = {'anchor': ANCHOR, 'prior_output_sha256': bytes_sha(current), 'prior_output_bytes': len(current),
                    'prior_metadata_sha256': bytes_sha(metadata_bytes), 'source_report_sha256': digest(source),
                    'append_sha256': bytes_sha(appendix), 'evidence_sha256': evidence, 'new_metadata': updated}
            with backup_path.open('xb') as handle:
                handle.write(metadata_bytes); handle.flush(); os.fsync(handle.fileno())
            with appendix_path.open('xb') as handle:
                handle.write(appendix); handle.flush(); os.fsync(handle.fileno())
            atomic_json(plan_path, plan)

        verify_evidence(plan['evidence_sha256'])
        remaining = appendix[len(current) - plan['prior_output_bytes']:]
        # O_APPEND is deliberate: no existing byte is ever rewritten/truncated.
        with canonical.open('ab', buffering=0) as handle:
            require(os.fstat(handle.fileno()).st_size == len(current), 'Another writer changed the canonical document')
            written = 0
            while written < len(remaining):
                n = handle.write(remaining[written:])
                require(n is not None and n > 0, 'Append write made no progress')
                written += n
            os.fsync(handle.fileno())
        final_content = canonical.read_bytes()
        require(bytes_sha(final_content[:plan['prior_output_bytes']]) == plan['prior_output_sha256']
                and bytes_sha(final_content) == plan['new_metadata']['output_sha256'], 'Append did not preserve the exact planned historical prefix')
        previous = read(backup_path); updated = plan['new_metadata']
        require(updated['sources'][:-1] == previous['sources']
                and updated['appends'][:-1] == previous.get('appends', []), 'Historical sources or appends would be lost')
        atomic_json(metadata_path, updated)
        verify_metadata(read(metadata_path), final_content, canonical)
        proof = {'status': 'PASS', 'anchor': ANCHOR, 'output': str(canonical),
                 'prior_document_preserved_as_exact_prefix': True, 'prior_output_bytes': plan['prior_output_bytes'],
                 'prior_output_sha256': plan['prior_output_sha256'], 'output_sha256': bytes_sha(final_content),
                 'source_report_sha256': plan['source_report_sha256'], 'append_sha256': plan['append_sha256'],
                 'previous_metadata_sha256': digest(backup_path), 'metadata_sha256': digest(metadata_path),
                 'previous_sources_retained': len(previous['sources']), 'n_sources': updated['n_sources'],
                 'already_appended': False}
        atomic_json(campaign / 'exp_res_append_audit.json', proof)
        return proof


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(append_report(args.campaign), ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
