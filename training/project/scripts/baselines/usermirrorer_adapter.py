#!/usr/bin/env python3
"""Label-blind finite-choice scoring for UserMirrorer and compatible HF LMs.

Inputs and labels MUST be separate. Only the input JSONL is opened. Complete
history is preserved by default, with overlong rows failing explicitly. A separate
matched-history variant can remove oldest complete lines. Target/question/options
are never truncated or replaced with a uniform vector.
Each shard writes one terminal success/failure per assigned UID, with resumable
checksummed per-row artifacts. Failures make the process exit nonzero.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from prepare_usermirrorer import (atomic_json, digest, json_hash, require, verify_model,
                                  upstream_identity, EXPOSURE, SHARED)

SCHEMA = 'conditional_usersim_baseline_prediction_v1'
RUN_SCHEMA = 'conditional_usersim_baseline_run_v1'
STYLE_NAMES = ('usermirrorer', 'direct_rating_icl', 'generic_feedback')
SOURCES = ('scripts/baselines/usermirrorer_adapter.py', 'scripts/baselines/prepare_usermirrorer.py')
FORBIDDEN = {'label', 'labels', 'answer', 'answer_index', 'gold', 'golds', 'gold_rating',
             'target_rating', 'target_feedback', 'ground_truth', 'is_correct', 'correct'}
INPUT_FIELDS = {'row_uid', 'id', 'domain', 'dataset', 'task', 'user_id', 'question', 'options',
                'option_values', 'ordered', 'context_prefix', 'history_lines', 'target_item',
                'metadata_sanitized'}
BEHAVIOR_PREFIX = 'Behavior: ['


def source_identity(root=ROOT):
    root = Path(root)
    return {p: digest(root / p) for p in SOURCES}


def reject_labels(value, location='input'):
    if isinstance(value, dict):
        for key, child in value.items():
            require(key not in FORBIDDEN, 'Forbidden supervision field at ' + location + '.' + key)
            reject_labels(child, location + '.' + key)
    elif isinstance(value, list):
        for i, child in enumerate(value):
            reject_labels(child, location + '[' + str(i) + ']')


def validate_input(row):
    require(isinstance(row, dict) and set(row) <= INPUT_FIELDS, 'Unknown or unsupported input field')
    reject_labels(row)
    for name in ('row_uid', 'id', 'domain', 'dataset', 'task', 'question', 'context_prefix'):
        require(isinstance(row.get(name), str) and bool(row[name].strip()), 'Missing input identity/text: ' + name)
    require(isinstance(row.get('user_id'), (int, str)) and not isinstance(row['user_id'], bool), 'Missing user identity')
    options = row.get('options')
    require(isinstance(options, list) and 2 <= len(options) <= 26
            and all(isinstance(x, str) and x.strip() for x in options)
            and len(set(options)) == len(options), 'Options must be 2..26 distinct nonempty strings')
    values = row.get('option_values')
    require(isinstance(values, list) and len(values) == len(options), 'Option values mismatch')
    require(type(row.get('ordered')) is bool, 'Ordered flag must be explicit')
    require(isinstance(row.get('history_lines'), list) and row['history_lines']
            and all(isinstance(x, str) and x.strip() for x in row['history_lines']), 'Need complete prior-history lines')
    require(isinstance(row.get('metadata_sanitized', {}), dict), 'Sanitized metadata must be an object')
    if 'target_item' in row:
        require(isinstance(row['target_item'], dict), 'Target item must contain static metadata only')
        sensitive = {'rating', 'score', 'review', 'feedback', 'is_click', 'is_like', 'is_follow',
                     'is_forward', 'watch_time', 'play_time', 'watch_ratio', 'label', 'answer_index'}
        def check_target(value):
            if isinstance(value, dict):
                for key, child in value.items():
                    require(key.lower() not in sensitive, 'Target item contains outcome/feedback: ' + key)
                    check_target(child)
            elif isinstance(value, list):
                for child in value: check_target(child)
        check_target(row['target_item'])
    return row


def load_inputs(path, num_shards=1, shard_index=0):
    require(num_shards >= 1 and 0 <= shard_index < num_shards, 'Invalid shard')
    rows = []; seen = set(); counts = Counter(); total = 0
    with Path(path).open() as f:
        for i, line in enumerate(f):
            require(bool(line.strip()), 'Empty input line')
            row = validate_input(json.loads(line))
            require(row['row_uid'] not in seen, 'Duplicate input UID')
            seen.add(row['row_uid']); counts[row['domain']] += 1; total += 1
            if i % num_shards == shard_index:
                rows.append(row)
    require(total > 0 and rows, 'Empty input or shard')
    return rows, {'input_sha256': digest(path), 'total_rows': total, 'domain_counts': dict(counts),
                  'num_shards': num_shards, 'shard_index': shard_index, 'assigned_rows': len(rows),
                  'assigned_uids_sha256': json_hash([r['row_uid'] for r in rows])}


def verify_input_ready(input_path, ready_path, identity):
    """Verify only input evidence; never open the separate labels file."""
    ready = json.loads(Path(ready_path).read_text()); spec = ready.get('inputs', {})
    require(Path(spec.get('path', '')).resolve() == Path(input_path).resolve()
            and spec.get('sha256') == identity['input_sha256']
            and spec.get('bytes') == Path(input_path).stat().st_size
            and spec.get('rows') == ready.get('rows') == identity['total_rows'], 'Changed/unsealed input export')
    require(ready.get('domains') == identity['domain_counts'], 'Input domain coverage differs from READY')
    return digest(ready_path)


def generic_model_identity(model_path, tokenizer_path, manifest_path):
    """Accept the root official-model preparation schema without relabeling it."""
    model_path, tokenizer_path = Path(model_path).resolve(), Path(tokenizer_path).resolve()
    proof = json.loads(Path(manifest_path).read_text())
    require(proof.get('status') == 'PASS', 'Generic model needs PASS file identity')
    claimed_path = proof.get('local_dir', proof.get('model_path'))
    require(claimed_path and Path(claimed_path).resolve() == model_path, 'Generic model manifest path differs')
    entries = proof.get('files_sha256')
    if entries is None:
        entries = {name: info['sha256'] for name, info in proof.get('files', {}).items()}
    require(isinstance(entries, dict) and 'config.json' in entries and entries, 'Model manifest file map is missing')
    for name, expected in entries.items():
        file = (model_path / name).resolve()
        require(file.is_relative_to(model_path) and digest(file) == expected, 'Generic model file changed: ' + name)
    shards = list(model_path.glob('*.safetensors'))
    require(shards and all(x.name in entries for x in shards), 'Unsealed generic model shard')
    require(tokenizer_path.is_relative_to(model_path), 'Generic tokenizer must be inside sealed model directory')
    tokenizer_names = ('tokenizer.json', 'tokenizer_config.json')
    for name in tokenizer_names:
        relative = str((tokenizer_path / name).relative_to(model_path))
        require(relative in entries, 'Unsealed generic tokenizer: ' + relative)
    return proof


def official_systems(upstream):
    # Read literal prompt constants without importing the upstream vLLM stack.
    template = Path(upstream) / 'usermirrorer/generator/template.py'
    result = {}
    for node in ast.parse(template.read_text()).body:
        if isinstance(node, ast.Assign):
            for name in node.targets:
                if isinstance(name, ast.Name) and name.id in ('default_system', 'direct_system'):
                    result[name.id] = ast.literal_eval(node.value)
    require(set(result) == {'default_system', 'direct_system'}, 'Official prompt constants absent')
    return result


def option_tokens(tokenizer, n):
    labels = [chr(65 + i) for i in range(n)]
    encoded = [tokenizer.encode(x, add_special_tokens=False) for x in labels]
    require(all(len(x) == 1 for x in encoded), 'Option labels are not single tokens')
    ids = [x[0] for x in encoded]
    require(len(set(ids)) == n, 'Option label token collision')
    require(all(tokenizer.decode([i], skip_special_tokens=False) == s for i, s in zip(ids, labels)),
            'Option token decoding differs')
    return labels, ids


def build_messages(row, lines, style, mode, systems):
    options = '\n'.join('[' + chr(65 + i) + '] ' + x for i, x in enumerate(row['options']))
    order = row.get('metadata_sanitized', {}).get('history_order')
    history_order = {'oldest_first': 'oldest to newest', 'newest_first': 'newest to oldest'}.get(order, 'original supplied order')
    # Target context and question are carried verbatim. No target_item feedback
    # fields or metadata are interpolated; the common exporter seals their text.
    if style == 'usermirrorer':
        system = systems['direct_system' if mode == 'direct' else 'default_system']
        user = '# User Profile\n' + row['context_prefix']
        user += '\n\n## History\n' + '\n'.join(lines)
        user += '\n\n# Question\n' + row['question'] + '\n\n# Exposure List\n' + options
        prefix = BEHAVIOR_PREFIX if mode == 'direct' else 'Thought:\nStimulus:'
    else:
        system = ('Predict the real user\'s response from their earlier interactions and the target item. '
                  'Choose exactly one option. Do not use generic popularity in place of this user\'s preferences.')
        if style == 'direct_rating_icl':
            system += (' Use the prior ratings and reviews to infer the user\'s likely evaluation of the target. '
                       'When reasoning, write a hypothetical review before choosing the rating.')
        user = row['context_prefix'] + '\n\nUser history (' + history_order + '):\n' + '\n'.join(lines)
        user += '\n\nQuestion: ' + row['question'] + '\nOptions:\n' + options
        user += '\nChoose the option letter in the format Behavior: [A].'
        prefix = BEHAVIOR_PREFIX if mode == 'direct' else ('Hypothetical review:\n' if style == 'direct_rating_icl' else 'Thought:\n')
    return [{'role': 'system', 'content': system}, {'role': 'user', 'content': user},
            {'role': 'assistant', 'content': prefix}]


def encode_messages(tokenizer, messages):
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False,
                                         continue_final_message=True)
    ids = tokenizer.encode(text, add_special_tokens=False)
    return text, ids


def pack_prompt(row, tokenizer, max_input_tokens=16384, style='usermirrorer', mode='direct', systems=None,
                history_policy='frozen_keep_all'):
    validate_input(row)
    require(style in STYLE_NAMES and mode in ('direct', 'reasoning') and max_input_tokens > 0, 'Invalid prompt recipe')
    require(systems is not None or style != 'usermirrorer', 'Official systems required')
    labels, ids = option_tokens(tokenizer, len(row['options']))
    lines = row['history_lines']

    def render(start):
        return encode_messages(tokenizer, build_messages(row, lines[start:], style, mode, systems))

    require(history_policy in ('frozen_keep_all', 'matched_history_suffix'), 'Unknown history policy')
    if history_policy == 'frozen_keep_all':
        prompt, prompt_ids = render(0)
        require(len(prompt_ids) <= max_input_tokens,
                'Frozen complete history exceeds model/template budget; no per-model truncation is allowed')
        if mode == 'direct': validate_slot(tokenizer, prompt, prompt_ids, labels, ids)
        return {'prompt': prompt, 'input_ids': prompt_ids, 'option_token_ids': ids,
                'option_labels': labels, 'context_audit': {
                    'prompt_sha256': hashlib.sha256(prompt.encode()).hexdigest(),
                    'input_ids_sha256': json_hash(prompt_ids), 'n_tokens': len(prompt_ids),
                    'max_input_tokens': max_input_tokens, 'history_supplied_count': len(lines),
                    'history_kept_count': len(lines), 'history_dropped_count': 0,
                    'history_policy': 'frozen_keep_all', 'target_question_options_preserved': True,
                    'prompt_style': style, 'inference_mode': mode,
                    'rating_adaptation': 'Behavior options encode task answers rather than distinct exposed items'}}

    _, empty = render(len(lines))
    require(len(empty) < max_input_tokens, 'Target plus full question/options exceeds token budget')
    start = len(lines); used = len(empty)
    while start:
        extra = len(tokenizer.encode('\n' + lines[start - 1], add_special_tokens=False))
        if used + extra > max_input_tokens:
            break
        start -= 1; used += extra
    prompt, prompt_ids = render(start)
    while len(prompt_ids) > max_input_tokens and start < len(lines):
        start += 1; prompt, prompt_ids = render(start)
    while start:
        more, more_ids = render(start - 1)
        if len(more_ids) > max_input_tokens:
            break
        start -= 1; prompt, prompt_ids = more, more_ids
    require(start < len(lines), 'No complete historical interaction fits; row must fail explicitly')
    if mode == 'direct':
        validate_slot(tokenizer, prompt, prompt_ids, labels, ids)
    return {'prompt': prompt, 'input_ids': prompt_ids, 'option_token_ids': ids,
            'option_labels': labels, 'context_audit': {
                'prompt_sha256': hashlib.sha256(prompt.encode()).hexdigest(),
                'input_ids_sha256': json_hash(prompt_ids), 'n_tokens': len(prompt_ids),
                'max_input_tokens': max_input_tokens, 'history_supplied_count': len(lines),
                'history_kept_count': len(lines) - start, 'history_dropped_count': start,
                'history_policy': 'matched_history_suffix: newest complete supplied lines; controlled variant only',
                'target_question_options_preserved': True,
                'prompt_style': style, 'inference_mode': mode,
                'rating_adaptation': 'Behavior options encode task answers rather than distinct exposed items',
            }}


def validate_slot(tokenizer, prompt, prompt_ids, labels, token_ids):
    for label, token_id in zip(labels, token_ids):
        full = tokenizer.encode(prompt + label, add_special_tokens=False)
        require(full == [*prompt_ids, token_id], 'Option changes prefix tokenization; incompatible scoring slot')


def distribution(scores):
    scores = [float(x) for x in scores]
    require(len(scores) >= 2 and all(math.isfinite(x) for x in scores), 'Invalid option logits/logprobs')
    z = max(scores); logz = z + math.log(sum(math.exp(x - z) for x in scores))
    logp = [x - logz for x in scores]; p = [math.exp(x) for x in logp]
    require(abs(sum(p) - 1) < 1e-8, 'Incomplete option probability distribution')
    return p, logp, max(range(len(p)), key=scores.__getitem__)


class TransformersBackend:
    def __init__(self, args, tokenizer):
        import torch
        from transformers import AutoModelForCausalLM
        self.torch, self.tokenizer, self.args = torch, tokenizer, args
        dtype = {'bfloat16': torch.bfloat16, 'float16': torch.float16, 'float32': torch.float32}[args.dtype]
        self.model = AutoModelForCausalLM.from_pretrained(args.model_path, local_files_only=True,
            trust_remote_code=False, dtype=dtype, attn_implementation='sdpa').to(args.device)
        self.model.eval().requires_grad_(False)

    def score(self, packed):
        torch = self.torch; inputs = [p['input_ids'] for p in packed]
        width = max(map(len, inputs)); pad = self.tokenizer.pad_token_id
        if pad is None: pad = self.tokenizer.eos_token_id
        tensor = torch.tensor([[pad] * (width - len(x)) + x for x in inputs], device=self.args.device)
        mask = torch.tensor([[0] * (width - len(x)) + [1] * len(x) for x in inputs], device=self.args.device)
        # Explicit left-padding positions preserve single-row logits in a batch.
        positions = mask.cumsum(-1) - 1; positions.masked_fill_(mask == 0, 0)
        with torch.inference_mode():
            logits = self.model(input_ids=tensor, attention_mask=mask, position_ids=positions,
                                use_cache=False, logits_to_keep=1).logits[:, -1].double()
        return [distribution(logits[i, p['option_token_ids']].cpu().tolist()) for i, p in enumerate(packed)]

    def reason(self, packed):
        torch = self.torch
        from transformers import StoppingCriteria, StoppingCriteriaList
        tokenizer = self.tokenizer
        class StopAtBehavior(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                return BEHAVIOR_PREFIX in tokenizer.decode(input_ids[0, -40:], skip_special_tokens=False)
        results = []
        for p in packed:
            tensor = torch.tensor([p['input_ids']], device=self.args.device)
            with torch.inference_mode():
                result = self.model.generate(input_ids=tensor, attention_mask=torch.ones_like(tensor),
                    do_sample=False, max_new_tokens=self.args.analysis_max_tokens,
                    pad_token_id=tokenizer.eos_token_id,
                    stopping_criteria=StoppingCriteriaList([StopAtBehavior()]))
            generated = tokenizer.decode(result[0, tensor.shape[1]:], skip_special_tokens=False)
            results.append(generated)
        return results


class VLLMBackend:
    def __init__(self, args, tokenizer):
        from vllm import LLM, SamplingParams
        self.params, self.args, self.tokenizer = SamplingParams, args, tokenizer
        self.model = LLM(model=str(args.model_path), tokenizer=str(args.tokenizer_path),
            dtype=args.dtype, trust_remote_code=False, tensor_parallel_size=args.tensor_parallel_size,
            max_model_len=args.max_input_tokens + args.analysis_max_tokens + 96,
            gpu_memory_utilization=args.gpu_memory_utilization, enable_prefix_caching=True,
            # vLLM V1 defaults to RAW full-vocabulary top-k logprobs, before the
            # allowed-token mask. Request processed values so all K finite
            # options are the actual top K. At T=1 with every other processor
            # disabled this is exactly the raw-option conditional softmax.
            logprobs_mode='processed_logprobs', max_logprobs=26,
            generation_config='vllm', enforce_eager=getattr(args, 'enforce_eager', True), seed=args.seed)

    def score(self, packed):
        params = [self.params(temperature=1.0, max_tokens=1, seed=self.args.seed,
            top_p=1.0, top_k=-1, min_p=0., presence_penalty=0., frequency_penalty=0., repetition_penalty=1.,
            logprobs=len(p['option_token_ids']), allowed_token_ids=p['option_token_ids']) for p in packed]
        results = self.model.generate([{'prompt_token_ids': p['input_ids']} for p in packed], params, use_tqdm=False)
        require(len(results) == len(packed), 'vLLM dropped rows')
        values = []
        for p, r in zip(packed, results):
            logprobs = r.outputs[0].logprobs[0]
            require(set(p['option_token_ids']) <= set(logprobs), 'vLLM returned incomplete option log probabilities')
            values.append(distribution([logprobs[i].logprob for i in p['option_token_ids']]))
        return values

    def reason(self, packed):
        # Deterministic greedy rationale makes resume/sharding independent of
        # request order. This is an explicit adaptation of official sampled CoT.
        params = self.params(temperature=0, max_tokens=self.args.analysis_max_tokens,
                             stop=[BEHAVIOR_PREFIX], seed=self.args.seed)
        results = self.model.generate([{'prompt_token_ids': p['input_ids']} for p in packed], params, use_tqdm=False)
        return [r.outputs[0].text for r in results]


class LazyBackend:
    """A complete resumed output never loads a model or touches CUDA."""
    def __init__(self, factory): self.factory, self.value = factory, None
    def get(self):
        if self.value is None: self.value = self.factory()
        return self.value
    def score(self, packed): return self.get().score(packed)
    def reason(self, packed): return self.get().reason(packed)


def add_reasoning(packed, texts, tokenizer, args):
    require(len(packed) == len(texts), 'Missing reasoning outputs')
    result = []
    for p, text in zip(packed, texts):
        require(isinstance(text, str), 'Invalid reasoning output')
        text = text.split(BEHAVIOR_PREFIX, 1)[0]
        prompt = p['prompt'] + text + '\n' + BEHAVIOR_PREFIX
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        require(len(ids) <= args.max_input_tokens + args.analysis_max_tokens + 64, 'Reasoning exceeded reserved context')
        validate_slot(tokenizer, prompt, ids, p['option_labels'], p['option_token_ids'])
        result.append({**p, 'prompt': prompt, 'input_ids': ids,
            'context_audit': {**p['context_audit'], 'scoring_n_tokens': len(ids),
                              'reasoning_sha256': hashlib.sha256(text.encode()).hexdigest(),
                              'reasoning_text': text, 'reasoning_policy': 'greedy, one rationale, no GT',
                              'scoring_input_ids_sha256': json_hash(ids)}})
    return result


def validate_prediction(value, row, config_sha):
    require(value.get('schema') == SCHEMA and value.get('row_uid') == row['row_uid']
            and value.get('input_row_sha256') == json_hash(row)
            and value.get('config_sha256') == config_sha, 'Resumed prediction identity changed')
    record = dict(value); claimed = record.pop('record_sha256', None)
    require(claimed == json_hash(record), 'Resumed prediction checksum changed')
    if value['status'] == 'success':
        p, lp = value['probabilities'], value['log_probabilities']
        require(len(p) == len(lp) == len(row['options']), 'Probability count mismatch')
        require(all(math.isfinite(x) and 0 <= x <= 1 for x in p)
                and all(math.isfinite(x) for x in lp) and abs(sum(p) - 1) < 1e-7,
                'Invalid resumed probabilities')
        require(max(abs(math.exp(x) - y) for x, y in zip(lp, p)) < 1e-7, 'Log probabilities differ')
        require(value['prediction_index'] == max(range(len(p)), key=lp.__getitem__), 'Argmax differs')
    else:
        require(value['status'] == 'failure' and value['probabilities'] is None
                and value['prediction_index'] is None and value.get('error'), 'Failure must be explicit')


def run_rows(rows, config, args, tokenizer, systems, backend=None):
    output = Path(args.output).resolve(); output.parent.mkdir(parents=True, exist_ok=True)
    parts = output.with_name(output.name + '.parts'); parts.mkdir(exist_ok=True)
    config_sha = json_hash(config); config_path = output.with_name(output.name + '.run_config.json')
    if config_path.exists():
        require(args.resume and json.loads(config_path.read_text()) == config, 'Resume config differs')
    else:
        require(not args.resume and not output.exists() and not list(parts.glob('*.json')), 'Unowned existing output/parts')
        atomic_json(config_path, config)
    complete_path = output.with_name(output.name + '.COMPLETE.json')
    if complete_path.exists():
        prior = json.loads(complete_path.read_text())
        require(prior.get('config_sha256') == config_sha and output.is_file()
                and prior.get('output_sha256') == digest(output), 'Changed completed output/identity')
    restored = {}; pending = []; known_parts = set()
    for row in rows:
        key = hashlib.sha256(row['row_uid'].encode()).hexdigest() + '.json'; known_parts.add(key)
        path = parts / key
        if path.exists():
            require(args.resume, 'Existing row without --resume')
            value = json.loads(path.read_text()); validate_prediction(value, row, config_sha)
            if value['status'] == 'failure' and getattr(args, 'retry_failures', False):
                path.rename(path.with_name(path.name + '.failure.' + str(time.time_ns())))
                pending.append(row)
            else:
                restored[row['row_uid']] = value
        else:
            pending.append(row)
    require({p.name for p in parts.glob('*.json')} <= known_parts, 'Unexpected/foreign row in resumable output')

    def save(row, packed=None, scored=None, error=None):
        value = {'schema': SCHEMA, 'row_uid': row['row_uid'], 'id': row['id'], 'domain': row['domain'],
            'dataset': row['dataset'], 'task': row['task'], 'user_id': row['user_id'],
            'model': config['model'], 'status': 'failure' if error else 'success',
            'input_row_sha256': json_hash(row), 'config_sha256': config_sha,
            'probabilities': None if error else scored[0], 'log_probabilities': None if error else scored[1],
            'prediction_index': None if error else scored[2],
            'context_audit': packed['context_audit'] if packed else {},
            'exposure_audit': config['exposure_audit']}
        if error: value['error'] = {'type': type(error).__name__, 'message': str(error)[:2000]}
        value['record_sha256'] = json_hash(value)
        atomic_json(parts / (hashlib.sha256(row['row_uid'].encode()).hexdigest() + '.json'), value)
        restored[row['row_uid']] = value

    for offset in range(0, len(pending), args.batch_size):
        batch = pending[offset:offset + args.batch_size]; packed = []; good = []
        for row in batch:
            try:
                p = pack_prompt(row, tokenizer, args.max_input_tokens, args.prompt_style, args.inference_mode, systems,
                                args.history_policy)
                packed.append(p); good.append(row)
            except Exception as e:
                save(row, error=e)
        if good:
            try:
                if args.inference_mode == 'reasoning':
                    packed = add_reasoning(packed, backend.reason(packed), tokenizer, args)
                scored = backend.score(packed)
                require(len(scored) == len(good), 'Backend did not return every row')
                for row, p, score in zip(good, packed, scored):
                    # Validate fresh results through the same rigorous resume path.
                    pvec, logp, pred = score
                    require(len(pvec) == len(row['options']) and len(logp) == len(pvec), 'Backend option coverage differs')
                    require(all(math.isfinite(x) for x in logp), 'Nonfinite option log probability')
                    save(row, p, scored=score)
            except Exception as e:
                for row, p in zip(good, packed): save(row, p, error=e)
        if offset % max(args.batch_size, 100) == 0:
            print(json.dumps({'completed': len(restored), 'assigned_rows': len(rows),
                              'failures': sum(x['status'] == 'failure' for x in restored.values())}), flush=True)
    values = [restored[r['row_uid']] for r in rows]
    for row, value in zip(rows, values): validate_prediction(value, row, config_sha)
    temp = output.with_name(output.name + '.tmp.' + str(os.getpid()))
    with temp.open('w') as f:
        for value in values: f.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n')
        f.flush(); os.fsync(f.fileno())
    temp.replace(output)
    failures = sum(v['status'] != 'success' for v in values)
    summary = {'schema': RUN_SCHEMA, 'status': 'FAIL' if failures else 'PASS', 'model': config['model'],
        'production_result_eligible': not failures, 'n_rows': len(values), 'n_failures': failures,
        'config_sha256': config_sha, 'output_sha256': digest(output),
        'input_identity': config['input_identity'], 'exposure_audit': config['exposure_audit']}
    atomic_json(complete_path, summary)
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', required=True, type=Path)
    p.add_argument('--input-ready', type=Path, help='Defaults to sibling READY.json; only input hashes are read')
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--model-path', type=Path, default=SHARED / 'models/UserMirrorer-Qwen-DPO')
    p.add_argument('--tokenizer-path', type=Path)
    p.add_argument('--model-label')
    p.add_argument('--model-manifest', type=Path, help='For generic HF models, sealed identity JSON covering actual model/tokenizer files')
    p.add_argument('--upstream', type=Path, default=ROOT / 'third_party/baselines/usermirrorer')
    p.add_argument('--prompt-style', choices=STYLE_NAMES, default='usermirrorer')
    p.add_argument('--inference-mode', choices=('direct', 'reasoning'), default='direct')
    p.add_argument('--backend', choices=('transformers', 'vllm'), default='vllm')
    p.add_argument('--enforce-eager', action=argparse.BooleanOptionalAction, default=True,
                   help='Disable vLLM torch.compile/CUDA graph compilation for the installed runtime')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--dtype', choices=('bfloat16', 'float16', 'float32'), default='bfloat16')
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--max-input-tokens', type=int, default=16384)
    p.add_argument('--history-policy', choices=('frozen_keep_all', 'matched_history_suffix'), default='frozen_keep_all')
    p.add_argument('--analysis-max-tokens', type=int, default=512)
    p.add_argument('--tensor-parallel-size', type=int, default=1)
    p.add_argument('--gpu-memory-utilization', type=float, default=0.90)
    p.add_argument('--num-shards', type=int, default=1)
    p.add_argument('--shard-index', type=int, default=0)
    p.add_argument('--seed', type=int, default=20261022)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--retry-failures', action='store_true', help='With --resume, preserve old failure evidence and retry failed rows')
    p.add_argument('--prepare-only', action='store_true')
    p.add_argument('--cpu-smoke', action='store_true', help='CPU tokenizer/prompt check only, never fabricated predictions')
    args = p.parse_args(argv)
    require(args.batch_size > 0 and args.analysis_max_tokens > 0 and args.tensor_parallel_size > 0, 'Invalid inference budgets')
    args.model_path = args.model_path.resolve()
    args.tokenizer_path = (args.tokenizer_path or
                          (args.model_path / 'tokenizer' if (args.model_path / 'tokenizer').is_dir() else args.model_path)).resolve()
    require(args.output.resolve() != args.input.resolve(), 'Output must not overwrite input')
    require(not args.output.resolve().is_relative_to(args.model_path), 'Output cannot modify model directory')
    rows, identity = load_inputs(args.input, args.num_shards, args.shard_index)
    ready_path = args.input_ready or args.input.parent / 'READY.json'
    if ready_path.exists(): identity['ready_sha256'] = verify_input_ready(args.input, ready_path, identity)
    else: require(args.cpu_smoke, 'Production/prepare input requires its READY.json seal')
    source = upstream_identity(args.upstream)
    systems = official_systems(args.upstream)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path, local_files_only=True, trust_remote_code=False)
    tokenizer.padding_side = 'left'
    if args.cpu_smoke or args.prepare_only:
        stats = Counter(); failures = []; lengths = []
        for row in rows:
            try:
                packed = pack_prompt(row, tokenizer, args.max_input_tokens, args.prompt_style, args.inference_mode, systems,
                                     args.history_policy)
                stats['n_rows'] += 1; stats['history_kept'] += packed['context_audit']['history_kept_count']
                stats['history_dropped'] += packed['context_audit']['history_dropped_count']
                lengths.append(packed['context_audit']['n_tokens'])
                if stats['n_rows'] % 1000 == 0:
                    print(json.dumps({'prepare_rows': stats['n_rows'], 'assigned_rows': len(rows),
                                      'failures': len(failures)}), flush=True)
            except Exception as e: failures.append({'row_uid': row['row_uid'], 'error': str(e)})
        if lengths: stats['max_n_tokens'] = max(lengths)
        proof = {'schema': RUN_SCHEMA, 'status': 'FAIL' if failures else 'PASS', 'production_result_eligible': False,
                 'input_identity': identity, 'prompt_style': args.prompt_style, 'mode': args.inference_mode,
                 'cuda_loaded': False, 'statistics': dict(stats), 'failures': failures,
                 'source_sha256': source_identity(), 'upstream': source}
        atomic_json(args.output.with_name(args.output.name + '.PREPARED.json'), proof)
        print(json.dumps(proof, ensure_ascii=False)); return 2 if failures else 0
    if args.model_manifest:
        model = generic_model_identity(args.model_path, args.tokenizer_path, args.model_manifest)
        exposure = model.get('exposure_audit', {'label': 'generic-pretraining-exposure-unknown',
            'strict_unseen_domain_evidence': False,
            'source_training_domain_exposure': model.get('training_domain_exposure', 'unknown')})
    else:
        model = verify_model(args.model_path); exposure = EXPOSURE
        require(args.tokenizer_path == args.model_path / 'tokenizer', 'Official model must use its sealed base tokenizer')
    model_config = json.loads((args.model_path / 'config.json').read_text())
    window = model_config.get('max_position_embeddings') or model_config.get('text_config', {}).get('max_position_embeddings')
    reserve = args.analysis_max_tokens + 96 if args.inference_mode == 'reasoning' else 96
    require(isinstance(window, int) and args.max_input_tokens + reserve <= window,
            'Requested input plus scoring/reasoning reserve exceeds actual model context')
    config = {'schema': RUN_SCHEMA, 'model': args.model_label or model.get('repo_id', str(args.model_path)),
        'model_path': str(args.model_path), 'model_identity_sha256': json_hash(model),
        'tokenizer_path': str(args.tokenizer_path), 'tokenizer_files_sha256':
            {x.name: digest(x) for x in args.tokenizer_path.iterdir() if x.is_file()},
        'input_identity': identity, 'prompt_style': args.prompt_style, 'inference_mode': args.inference_mode,
        'temperature': 1., 'reasoning_policy': 'greedy, one rationale' if args.inference_mode == 'reasoning' else None,
        'probability_protocol': 'raw option-logit conditional softmax T=1; no calibration',
        'vllm_logprobs_mode': 'processed_logprobs; allowed-mask only, all penalties/topk/topp disabled',
        'max_input_tokens': args.max_input_tokens, 'analysis_max_tokens': args.analysis_max_tokens,
        'history_policy': args.history_policy,
        'backend': args.backend, 'dtype': args.dtype, 'batch_size': args.batch_size, 'seed': args.seed,
        'enforce_eager': args.enforce_eager,
        'tensor_parallel_size': args.tensor_parallel_size, 'exposure_audit': exposure,
        'source_sha256': source_identity(), 'upstream': source,
        'packages': {name: importlib.metadata.version(name) for name in ('transformers', 'torch')}}
    if args.backend == 'vllm': config['packages']['vllm'] = importlib.metadata.version('vllm')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.with_name(args.output.name + '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        backend = LazyBackend(lambda: VLLMBackend(args, tokenizer) if args.backend == 'vllm'
                              else TransformersBackend(args, tokenizer))
        summary = run_rows(rows, config, args, tokenizer, systems, backend)
    print(json.dumps(summary, ensure_ascii=False)); return 2 if summary['n_failures'] else 0


if __name__ == '__main__':
    raise SystemExit(main())
