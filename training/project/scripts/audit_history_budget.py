"""Measure exact 8k history coverage for the active fixed training subset."""
import _bootstrap
import argparse
import json
import time
from pathlib import Path
import numpy as np
from laya_usersim.packed_data import PackedQuestions
from laya_usersim.state import render_state
from laya_usersim.context import DEFAULT_MODEL, CONTEXT_LENGTH


def summary(values):
    values = np.asarray(values)
    return {'min': float(values.min()), 'p10': float(np.percentile(values, 10)),
            'median': float(np.median(values)), 'p90': float(np.percentile(values, 90)),
            'max': float(values.max()), 'mean': float(values.mean())}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', default='data/processed/kuairand_temporal_v1')
    p.add_argument('--indices', default='data/processed/kuairand_train_10k_matched_v1/indices.npy')
    p.add_argument('--out', default='results/history_8k_10k_matched_v1')
    a = p.parse_args()
    indices = np.load(a.indices)
    ds = PackedQuestions(a.data, 'train', DEFAULT_MODEL, example_indices=indices)
    if not ds.tok.is_fast: raise ValueError('Fast tokenizer required for exact character offsets')
    # Audit the untruncated text in this process only; training remains capped at 8192.
    ds.tok.model_max_length = 10**9
    header_lengths = np.array([len(head) for head, _, _ in ds.headers])
    rooms = CONTEXT_LENGTH - header_lengths - 1
    n = len(indices); lengths = np.zeros(n, dtype=np.int32)
    retained = np.zeros((n, len(rooms)), dtype=np.int16)
    targets = ds.targets[indices]; history_lengths = targets[:, 2] - targets[:, 1]
    labels = ds.arrays['labels'][targets[:, 0]]; valid = labels >= 0
    users = ds.arrays['user_id']; boundaries = np.r_[0, np.flatnonzero(users[1:] != users[:-1]) + 1]
    user_starts = boundaries[np.searchsorted(boundaries, targets[:, 0], side='right') - 1]
    available_past = targets[:, 2] - user_starts
    started = time.time()
    print(json.dumps({'event': 'start', 'exposures': n, 'min_state_budget': int(rooms.min()), 'max_state_budget': int(rooms.max())}), flush=True)
    for start in range(0, n, 32):
        texts = [render_state(ds.example(int(i))).replace(ds.tok.mask_token, ' ') for i in indices[start:start+32]]
        encoded = ds.tok(texts, add_special_tokens=False, truncation=False, return_offsets_mapping=True)
        for j, (text, tokens, offsets) in enumerate(zip(texts, encoded['input_ids'], encoded['offset_mapping'])):
            row = start + j; lengths[row] = len(tokens)
            lines = text.split('\n')
            ends = np.cumsum([len(line) + 1 for line in lines]) - 1
            history_ends = ends[4:]
            if len(history_ends) != history_lengths[row]: raise ValueError('History rendering changed')
            token_ends = np.maximum.accumulate(np.asarray(offsets)[:, 1])
            for qid, room in enumerate(rooms):
                cutoff = token_ends[min(room, len(tokens)) - 1]
                retained[row, qid] = np.searchsorted(history_ends, cutoff, side='right')
            if np.any(retained[row] > history_lengths[row]): raise ValueError('Invalid retained count')
        if (start + len(texts)) % 512 == 0 or start + len(texts) == n:
            print(json.dumps({'done': start + len(texts), 'total': n, 'elapsed_s': time.time()-started}), flush=True)
    fits = lengths[:, None] <= rooms[None, :]
    all_fit = (fits | ~valid).all(axis=1); any_fit = (fits & valid).any(axis=1)
    minimum = np.where(valid, retained, 32767).min(axis=1)
    maximum = np.where(valid, retained, -1).max(axis=1)
    old_history_omitted = available_past > history_lengths
    report = {
        'scope': 'all fixed 10000 training exposures, not a sample of them',
        'indices_path': a.indices, 'context_tokens': CONTEXT_LENGTH, 'n_exposures': n,
        'n_valid_behavior_questions': int(valid.sum()),
        'question_header_tokens': dict(zip(ds.keys, header_lengths.tolist())),
        'state_token_budgets': dict(zip(ds.keys, rooms.tolist())),
        'untruncated_state_token_lengths': summary(lengths),
        'prepared_history_records': summary(history_lengths),
        'prepared_history_at_64_count': int((history_lengths == 64).sum()),
        'full_64_record_windows_fitting_all_questions': int(((history_lengths == 64) & all_fit).sum()),
        'prepared_history_fits_all_valid_questions': {'count': int(all_fit.sum()), 'fraction': float(all_fit.mean())},
        'prepared_history_fits_any_valid_question': {'count': int(any_fit.sum()), 'fraction': float(any_fit.mean())},
        'valid_questions_with_full_history': {'count': int((fits & valid).sum()), 'fraction': float(fits[valid].mean())},
        'fully_retained_history_records_worst_question': summary(minimum),
        'fully_retained_history_records_best_question': summary(maximum),
        'fully_retained_history_records_over_valid_questions': summary(retained[valid]),
        'fully_retained_history_records_truncated_exposures_worst_question': summary(minimum[~all_fit]) if (~all_fit).any() else None,
        'available_past_records_in_processed_source': summary(available_past),
        'older_history_already_omitted_by_64_record_cap': {'count': int(old_history_omitted.sum()), 'fraction': float(old_history_omitted.mean())},
        'all_available_past_fits_all_valid_questions': {'count': int((all_fit & ~old_history_omitted).sum()), 'fraction': float((all_fit & ~old_history_omitted).mean())},
        'per_behavior': {key: {'questions': int(valid[:, q].sum()), 'full_history_count': int((fits[:, q] & valid[:, q]).sum()),
                                'full_history_fraction': float(fits[valid[:, q], q].mean()),
                                'retained_history_records': summary(retained[valid[:, q], q])}
                         for q, key in enumerate(ds.keys)},
        'notes': ['Prepared history is at most 64 strictly earlier exposures, ordered newest first.',
                  'State includes candidate video, instructions, and history; question/options and final SEP consume separate tokens.',
                  'Truncation is at token boundary and can leave a partial final history JSON record; partial records are not counted as fully retained.',
                  'Available past refers only to processed KuaiRand-Pure logs, not the user\'s complete real-world activity.',
                  'Existing token caches and running training were not modified; untruncated tokenization was used only in the audit process.'],
    }
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix('.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    np.savez_compressed(out.with_suffix('.npz'), indices=indices, full_state_tokens=lengths,
                        prepared_history=history_lengths, available_past=available_past,
                        retained_history=retained, valid_questions=valid, state_budgets=rooms)
    lines = ['# 8K历史容纳统计', '',
             f'范围：当前固定训练子集全部{n:,}条曝光、{int(valid.sum()):,}个有效行为问题。',
             f'8192 tokens中，问题/选项及特殊token占用{int(header_lengths.min()+1)}–{int(header_lengths.max()+1)}，剩余state预算为{int(rooms.min())}–{int(rooms.max())}；state包含候选视频和历史。', '',
             '| 项目 | 数量/比例 |', '|---|---:|',
             f'| 已准备历史在所有有效行为问题下都完整 | {int(all_fit.sum()):,}/{n:,}（{all_fit.mean():.2%}） |',
             f'| 已准备历史至少在一个有效问题下完整 | {int(any_fit.sum()):,}/{n:,}（{any_fit.mean():.2%}） |',
             f'| 按有效行为问题计完整历史 | {int((fits & valid).sum()):,}/{int(valid.sum()):,}（{fits[valid].mean():.2%}） |',
             f'| 准备时已达64条上限 | {int((history_lengths==64).sum()):,}/{n:,} |',
             f'| 满64条窗口且完整放入所有问题 | {int(((history_lengths==64)&all_fit).sum()):,} |',
             f'| 数据源中更早历史已因64条上限省略 | {int(old_history_omitted.sum()):,}/{n:,}（{old_history_omitted.mean():.2%}） |',
             f'| 数据源全部过去历史均准备且完整放入 | {int((all_fit & ~old_history_omitted).sum()):,}/{n:,}（{(all_fit & ~old_history_omitted).mean():.2%}） |', '',
             '| 长度统计 | P10 | 中位数 | P90 | 平均 |', '|---|---:|---:|---:|---:|']
    for label, values in [('未截断state tokens', lengths), ('准备历史条数', history_lengths), ('完整保留历史条数（每曝光最紧预算）', minimum), ('源数据可用过去条数', available_past)]:
        d=summary(values);lines.append(f'| {label} | {d["p10"]:.1f} | {d["median"]:.1f} | {d["p90"]:.1f} | {d["mean"]:.1f} |')
    if (~all_fit).any():
        d=summary(minimum[~all_fit]);lines.append(f'| 发生截断的样本：完整保留历史条数 | {d["p10"]:.1f} | {d["median"]:.1f} | {d["p90"]:.1f} | {d["mean"]:.1f} |')
    lines += ['', '历史按最近优先放入。被截断时，最后一条可能仅有部分字段；这里仅计完整保留的记录。',
              '“完整历史”须区分准备的最近最多64条与源数据中全部过去记录；Pure之外未收录的真实用户活动不在统计范围。']
    out.with_suffix('.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({k:report[k] for k in ['prepared_history_fits_all_valid_questions','fully_retained_history_records_worst_question','all_available_past_fits_all_valid_questions']}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
