#!/usr/bin/env python3
"""CPU-only full-model identity/coverage audit; never open label sidecars."""
import argparse
import collections
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import sys

os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['USE_TORCH'] = '0'
os.environ['USE_TF'] = '0'
os.environ['HF_HUB_OFFLINE'] = '1'
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/baselines'))


def audit(base, out):
    blocked, evidence = [], {}
    def open_guard(event, args):
        if event == 'open' and args and isinstance(args[0], (str, bytes)):
            value = os.fsdecode(args[0])
            if Path(value).name == 'labels.jsonl':
                blocked.append(value)
                raise PermissionError('Heldout labels are forbidden in integrity audit')
    sys.addaudithook(open_guard)
    def read(path):
        return json.loads(Path(path).read_text())
    def jsha(value):
        return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
            separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    def pin(path, expected=None):
        path = Path(path).resolve()
        if str(path) not in evidence:
            h = hashlib.sha256()
            with path.open('rb') as f:
                for chunk in iter(lambda: f.read(8 << 20), b''):
                    h.update(chunk)
            evidence[str(path)] = {'path': str(path), 'sha256': h.hexdigest(), 'bytes': path.stat().st_size}
        result = evidence[str(path)]
        assert expected is None or result['sha256'] == expected, str(path)
        return result
    def require(value, message):
        if not value:
            raise ValueError(message)

    # The scorer/controller may evolve after this snapshot, but the four final
    # producer seals and their captured attempt exit codes are immutable.
    execution = base / 'runs/parent_supplement/execution'
    state = read(execution / 'status.json')
    plan_path = base / 'runs/parent_supplement/campaign_plan.json'
    plan = read(plan_path)
    plan_sha = pin(plan_path)['sha256']
    first_path = base / 'runs/audits/parent_direct_first_shard.json'
    first = read(first_path)
    require(first['status'] == 'PASS', 'First-shard audit is not PASS')
    pin(first_path)
    model_dir = base / 'models/Qwen2.5-3B-Instruct'
    manifest_path = model_dir / 'baseline_model_manifest.json'
    manifest = read(manifest_path)
    require(manifest['repo_id'] == 'Qwen/Qwen2.5-3B-Instruct' and
            manifest['revision'] == 'aa8e72537993ba99e69dfaafa59ed015b17504d1' and
            manifest['status'] == 'PASS', 'Wrong official parent identity')
    pin(manifest_path, first['evidence']['parent_manifest']['sha256'])
    model_bytes = 0
    for name, expected in manifest['files_sha256'].items():
        spec = pin(model_dir / name, expected)
        official = manifest['files'][name].get('official_lfs_sha256')
        if official is not None:
            require(official == expected, 'Official HF LFS hash differs')
            model_bytes += spec['bytes']
    tokenizer_files = {p.name: pin(p)['sha256'] for p in (model_dir / 'tokenizer').iterdir() if p.is_file()}
    prompt_proof_path = base / 'runs/parent_supplement/prompt_equivalence.json'
    proof = read(prompt_proof_path)
    pin(prompt_proof_path, first['evidence']['prompt_equivalence']['sha256'])
    require(proof['status'] == 'PASS' and proof['tokenizer_files_sha256'] == tokenizer_files,
            'Pre-registered tokenizer/prompt equivalence differs')
    from usermirrorer_adapter import build_messages, official_systems
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_dir / 'tokenizer', local_files_only=True,
                                              trust_remote_code=False)
    systems = official_systems(base / 'third_party/usermirrorer')
    inputs_path = base / 'runs/data/test/inputs.jsonl'
    ready_path = inputs_path.parent / 'READY.json'
    ready = read(ready_path)
    input_sha = pin(inputs_path, ready['inputs']['sha256'])['sha256']
    ready_sha = pin(ready_path)['sha256']
    require(ready['rows'] == 31695, 'Main test denominator changed')
    model_output = base / 'runs/llm/qwen25_parent_direct'
    configs, shard_rows, shard_info = [], [], []
    shared_config = None
    for shard in range(4):
        key = f'qwen25_parent_direct_{shard}'
        stage = state['stages'][key]
        require(stage['status'] == 'PASS', 'Wait for actual controller PASS: ' + key)
        stage_path = execution / 'stages' / key / 'COMPLETE.json'
        stage_seal = read(stage_path)
        pin(stage_path)
        attempt = stage_seal['attempt']
        require(stage_seal['status'] == 'PASS' and stage_seal['plan_sha256'] == plan_sha
                and attempt.get('exit_code') == 0 and attempt.get('exit_code_observed') is True,
                'Controller did not observe exit0: ' + key)
        # Reject reused PID identities without requiring their original paths
        # to remain absent forever after normal OS PID reuse.
        identity = attempt['process_identity']
        proc = Path('/proc') / str(identity['pid'])
        same_old_process_alive = False
        try:
            raw = (proc / 'stat').read_text()
            tail = raw[raw.rfind(')') + 2:].split()
            current_argv = [os.fsdecode(x) for x in (proc / 'cmdline').read_bytes().split(b'\0') if x]
            same_old_process_alive = (int(tail[19]) == identity['start_ticks'] and current_argv == identity['argv'])
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            pass
        require(not same_old_process_alive, 'Controller PASS but original producer still exists')
        directory = model_output / f'shard{shard}'
        pred_path = directory / 'predictions.jsonl'
        config_path = directory / 'predictions.jsonl.run_config.json'
        seal_path = directory / 'predictions.jsonl.COMPLETE.json'
        cfg, seal = read(config_path), read(seal_path)
        pin(config_path)
        pin(seal_path)
        require(seal['status'] == 'PASS' and seal['n_failures'] == 0
                and seal['production_result_eligible'] is True, 'Incomplete producer seal')
        require(jsha(cfg) == seal['config_sha256'], 'Run config hash differs')
        pin(pred_path, seal['output_sha256'])
        for file, spec in stage_seal['files_sha256'].items():
            pin(file, spec['sha256'])
        require(cfg['model'] == manifest['repo_id'] and cfg['model_identity_sha256'] == jsha(manifest)
                and cfg['tokenizer_files_sha256'] == tokenizer_files, 'Cross-shard parent/tokenizer identity differs')
        identity_cfg = cfg['input_identity']
        require(identity_cfg['input_sha256'] == input_sha and identity_cfg['ready_sha256'] == ready_sha
                and identity_cfg['total_rows'] == 31695 and identity_cfg['domain_counts'] == ready['domains']
                and identity_cfg['num_shards'] == 4 and identity_cfg['shard_index'] == shard,
                'Input/shard identity differs')
        require(seal['input_identity'] == identity_cfg, 'Prediction seal input identity differs')
        common = dict(cfg)
        common.pop('input_identity')
        require(shared_config is None or common == shared_config, 'Non-shard run recipe changed')
        shared_config = common
        require(cfg['prompt_style'] == 'usermirrorer' and cfg['inference_mode'] == 'direct'
                and cfg['temperature'] == 1.0 and cfg['reasoning_policy'] is None
                and cfg['history_policy'] == 'frozen_keep_all' and cfg['max_input_tokens'] == 16384
                and cfg['analysis_max_tokens'] == 512 and cfg['seed'] == 20261022
                and cfg['backend'] == 'vllm' and cfg['batch_size'] == 8
                and cfg['enforce_eager'] is True and cfg['tensor_parallel_size'] == 1,
                'Recipe differs from fixed direct arm')
        for name, expected in cfg['source_sha256'].items():
            pin(ROOT / name, expected)
        for name, expected in cfg['upstream']['files_sha256'].items():
            pin(base / 'third_party/usermirrorer' / name, expected)
        rows = [json.loads(line) for line in pred_path.open()]
        require(len(rows) == seal['n_rows'] == identity_cfg['assigned_rows'], 'Partial shard')
        require(jsha([x['row_uid'] for x in rows]) == identity_cfg['assigned_uids_sha256'], 'UID seal differs')
        shard_rows.append(iter(rows))
        configs.append((cfg, seal))
        shard_info.append({'shard_index': shard, 'n_rows': len(rows),
            'producer_complete': pin(seal_path), 'prediction': pin(pred_path),
            'config': pin(config_path), 'controller_complete': pin(stage_path),
            'producer_exit_code': attempt['exit_code'], 'producer_identity': identity,
            'original_producer_still_alive': same_old_process_alive})
    counts, tasks, nopts, seen, ordered = collections.Counter(), collections.Counter(), collections.Counter(), set(), []
    max_sum_error = max_log_error = 0.0
    token_counts = []
    with inputs_path.open() as f:
        for index, line in enumerate(f):
            row = json.loads(line)
            pred = next(shard_rows[index % 4])
            require(row['row_uid'] == pred['row_uid'] and row['row_uid'] not in seen, 'UID order/coverage differs')
            seen.add(row['row_uid'])
            ordered.append(row['row_uid'])
            for field in ('id', 'domain', 'dataset', 'task', 'user_id'):
                require(row[field] == pred[field], 'Original row metadata changed: ' + field)
            require(pred['schema'] == 'conditional_usersim_baseline_prediction_v1'
                    and pred['status'] == 'success' and pred['model'] == manifest['repo_id'], 'Prediction schema/status/model differs')
            require(pred['input_row_sha256'] == jsha(row), 'Input row hash differs')
            record = dict(pred)
            require(record.pop('record_sha256') == jsha(record), 'Prediction record hash differs')
            require(pred['config_sha256'] == configs[index % 4][1]['config_sha256'], 'Record config hash differs')
            p, lp = pred['probabilities'], pred['log_probabilities']
            k = len(row['options'])
            require(len(p) == len(lp) == k and all(math.isfinite(x) and x >= 0 for x in p)
                    and all(math.isfinite(x) for x in lp), 'Invalid option probability vectors')
            se, le = abs(sum(p) - 1), max(abs(math.exp(l) - v) for l, v in zip(lp, p))
            max_sum_error, max_log_error = max(max_sum_error, se), max(max_log_error, le)
            require(se < 1e-6 and le < 1e-7, 'Probabilities are not normalized/consistent with LP')
            require(pred['prediction_index'] == max(range(k), key=p.__getitem__), 'Noncanonical first argmax')
            context = pred['context_audit']
            require(context['history_kept_count'] == context['history_supplied_count'] == len(row['history_lines'])
                    and context['history_dropped_count'] == 0 and context['history_policy'] == 'frozen_keep_all'
                    and context['target_question_options_preserved'] is True
                    and context['prompt_style'] == 'usermirrorer' and context['inference_mode'] == 'direct',
                    'Visible history/prompt protocol changed')
            text = tokenizer.apply_chat_template(build_messages(row, row['history_lines'], 'usermirrorer', 'direct', systems),
                    tokenize=False, add_generation_prompt=False, continue_final_message=True)
            require(hashlib.sha256(text.encode()).hexdigest() == context['prompt_sha256'], 'Prompt text hash differs')
            require(isinstance(context['input_ids_sha256'], str) and len(context['input_ids_sha256']) == 64
                    and all(c in '0123456789abcdef' for c in context['input_ids_sha256']),
                    'Missing token-ID hash')
            require(0 < context['n_tokens'] <= context['max_input_tokens'] == 16384, 'Invalid input token budget')
            token_counts.append(context['n_tokens'])
            counts[row['domain']] += 1
            tasks[row['domain'], row['task']] += 1
            nopts[k] += 1
    for iterator in shard_rows:
        require(next(iterator, None) is None, 'Unmatched extra prediction row')
    require(len(seen) == 31695 and dict(counts) == ready['domains'], 'Full seven-domain denominator differs')
    known_path = base / 'runs/campaign/usermirrorer_exposure_audit/audit.json'
    pin(known_path)
    known_uid = 'mind_large_dev_298825_N21018'
    require(known_uid in seen, 'Known MIND event unexpectedly removed from the main test')
    optional_score = {'status': 'NOT_YET_SEALED_OR_PASS', 'performance_recomputed': False}
    score_stage_path = execution / 'stages/score_qwen25_parent_direct/COMPLETE.json'
    metrics_path = model_output / 'metrics.json'
    if score_stage_path.exists() and metrics_path.exists():
        score_seal, m = read(score_stage_path), read(metrics_path)
        require(score_seal['status'] == m['status'] == 'PASS' and m['n_questions'] == 31695,
                'Existing score stage is inconsistent')
        for file, spec in score_seal['files_sha256'].items():
            pin(file, spec['sha256'])
        require(m['sources_sha256']['inputs'] == input_sha, 'Score input differs')
        expected_preds = {str(model_output / f'shard{i}/predictions.jsonl'): shard_info[i]['prediction']['sha256'] for i in range(4)}
        require(m['sources_sha256']['predictions'] == expected_preds, 'Score prediction closure differs')
        optional_score = {'status': 'PASS_INPUT_AND_PREDICTION_SHA_ONLY', 'n_questions': 31695,
                          'metrics': pin(metrics_path), 'controller_complete': pin(score_stage_path),
                          'outcome_metric_values_consulted': False, 'performance_recomputed': False}
    pin(Path(__file__))
    result = {
        'schema': 'qwen25_parent_direct_full_model_integrity_audit_v1', 'status': 'PASS',
        'created_at': dt.datetime.now(dt.timezone.utc).isoformat(),
        'model': manifest['repo_id'], 'model_revision': manifest['revision'],
        'comparison_role': 'UserMirrorer public-weight parent model, NOT the parent model of Decider',
        'scope': 'All four fixed direct-arm shards, complete original seven-domain test, no scoring or arm selection',
        'n_rows': len(seen), 'n_unique_uids': len(seen), 'domain_counts': dict(counts),
        'task_counts': [{'domain': k[0], 'task': k[1], 'rows': v} for k, v in sorted(tasks.items())],
        'option_count_distribution': dict(sorted(nopts.items())),
        'input_global_order_reconstructed_by': 'original row index modulo4; exact UID restoration, without rewriting predictions',
        'ordered_uid_sha256': jsha(ordered), 'shards': shard_info,
        'checks': {'all_four_controller_PASS_and_actual_exit0': True, 'all_four_producer_PASS_zero_failures': True,
            'all_UID_order_input_config_record_SHA': True, 'all_fixed_recipe_identical_except_shard_identity': True,
            'all_finite_normalized_p_logp': True, 'max_probability_sum_abs_error': max_sum_error,
            'max_exp_logp_abs_error': max_log_error, 'all_canonical_first_argmax': True,
            'all_prompt_text_reconstructed_without_retokenizing': True,
            'all_frozen_history_preserved': True, 'min_input_tokens': min(token_counts), 'max_input_tokens': max(token_counts),
            'all_official_parent_payloads_and_tokenizer_rehashed': True, 'official_lfs_weight_bytes_verified': model_bytes},
        'fixed_recipe': shared_config,
        'optional_existing_score_integrity': optional_score,
        'exposure': {'parent_pretraining_overlap': 'unknown, not certified clean',
            'known_usermirrorer_public_training_event_overlap': {'domain': 'mind', 'row_uid': known_uid, 'count': 1,
                'applies_to': 'UserMirrorer public training exposure audit, not proof about Qwen parent training'},
            'main_test_preserved': 31695, 'future_diagnostic': 'MIND3999 excludes the same known UID for every compared model; does not replace full test or certify the remaining cohort clean'},
        'no_labels_read': True, 'label_open_attempts': blocked, 'cuda_execution': False,
        'performance_computed': False,
        'predeclared_arm_policy': 'direct and reasoning arms fixed before outcomes, reported separately without choosing the better arm; final paired CI awaits registered full reporting',
        'evidence': list(evidence.values()),
        'limitations': ['Full token-ID lists were not re-tokenized; per-row token hash format and all rendered prompt texts were checked, supplemented by the prior official tokenizer equivalence audit.',
                       'No historical syscall tracing was added, no model inference or GT-based filtering was performed.',
                       'Checkpoint and prompt provenance do not establish that public pretraining is free from benchmark exposure.'],
    }
    require(not blocked and not out.exists(), 'Refuse overwrite or successful audit after forbidden open')
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    seal = {'schema': result['schema'] + '_seal', 'status': 'PASS', 'audit': pin(out)}
    out.with_suffix('.COMPLETE.json').write_text(json.dumps(seal, indent=2) + '\n')
    print(json.dumps({'out': str(out), 'sha256': seal['audit']['sha256'], 'rows': len(seen), 'status': 'PASS'}))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base', type=Path, default=Path('/data3/lyq/usersim_baselines_20261022'))
    p.add_argument('--out', type=Path)
    a = p.parse_args()
    audit(a.base.resolve(), a.out or a.base / 'runs/audits/parent_direct_full_model.json')
