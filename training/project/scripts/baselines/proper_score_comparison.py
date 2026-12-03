#!/usr/bin/env python3
"""Paired user-cluster uncertainty for simulator probability fidelity.

Consumes only frozen predictions. No fitting, temperature selection, or model
selection is performed. Lower NLL/Brier/RPS/MAE is better. Ordinal values may
be bin indices, so ordinal losses are reported per task, never pooled as seconds.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from compare_baselines import verify_seals
from metrics import atomic_json, digest, read_jsonl, require, validate_probability


def records(path):
    out = {}
    for row in read_jsonl(path):
        key = row['row_uid']
        require(key not in out, 'Duplicate UID')
        out[key] = row
    return out


def losses(inputs, labels, paths):
    predictions = {}
    for path in paths:
        for row in read_jsonl(path):
            uid = row['row_uid']
            require(uid not in predictions and uid in inputs, 'Duplicate/extra prediction UID')
            k, y = len(inputs[uid]['options']), labels[uid]['label_index']
            p, _, lp = validate_probability(row, k)
            require(type(y) is int and 0 <= y < k, 'Invalid scoring-only target')
            require(lp is not None or p[y] > 0, 'Need raw log probability for zero-probability GT')
            nll = -lp[y] if lp is not None else -math.log(p[y])
            truth = np.eye(k)[y]
            values = inputs[uid].get('option_values')
            numeric = values and len(values) == k and all(type(v) in (int, float) for v in values)
            ordered = inputs[uid].get('ordered', False)
            result = {'nll': nll, 'brier': float(np.square(np.asarray(p) - truth).sum())}
            if numeric and ordered:
                require(all(a < b for a, b in zip(values, values[1:])), 'Ordinal values must increase')
                result['rps'] = float(np.square(np.cumsum(p)[:-1] - np.cumsum(truth)[:-1]).mean())
                result['expected_mae'] = abs(float(np.dot(p, values)) - values[y])
            predictions[uid] = result
    require(set(predictions) == set(inputs) == set(labels), 'Exact paired UID coverage required')
    return predictions


def cluster_difference(users, model, reference, *, resamples=1000, seed=20261022):
    require(len(users) == len(model) == len(reference) and len(users) > 0, 'Invalid paired arrays')
    require(resamples >= 1, 'Need bootstrap replicates')
    model, reference = np.asarray(model, float), np.asarray(reference, float)
    require(np.isfinite(model).all() and np.isfinite(reference).all(), 'Nonfinite loss')
    names = sorted(set(users)); lookup = {u: i for i, u in enumerate(names)}
    group = np.asarray([lookup[u] for u in users], dtype=int)
    sums = np.bincount(group, weights=model-reference, minlength=len(names))
    counts = np.bincount(group, minlength=len(names))
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(resamples):
        multiplicity = rng.multinomial(len(names), np.full(len(names), 1/len(names)))
        boot.append(float(np.dot(multiplicity, sums) / np.dot(multiplicity, counts)))
    return {'n_questions': len(users), 'n_users': len(names), 'model_mean': float(model.mean()),
            'reference_mean': float(reference.mean()), 'delta_model_minus_reference': float((model-reference).mean()),
            'ci95_percentile': np.quantile(boot, [.025, .975]).tolist(),
            'lower_is_better': True, 'resamples': resamples}


def run(registry_path, out, *, resamples=1000, seed=20261022):
    registry_path, out = Path(registry_path).resolve(), Path(out).resolve()
    registry = json.loads(registry_path.read_text())
    require(registry['schema'] == 'baseline_comparison_registry_v1', 'Unknown registry')
    recipe = {'registry_sha256': digest(registry_path), 'source_sha256': digest(__file__),
              'metrics_sha256': digest(Path(__file__).with_name('metrics.py')),
              'seal_verifier_sha256': digest(Path(__file__).with_name('compare_baselines.py')),
              'resamples': resamples, 'seed': seed}
    if (out/'COMPLETE').exists():
        done = json.loads((out/'COMPLETE').read_text())
        require(done['recipe'] == recipe, 'Changed completed recipe')
        for p, sha in done['evidence_sha256'].items(): require(digest(p) == sha, 'Changed sealed evidence')
        require(digest(out/'comparison.json') == done['comparison_sha256'], 'Changed completed comparison')
        return json.loads((out/'comparison.json').read_text())
    out.mkdir(parents=True, exist_ok=True)
    entries = registry['entries']; index = {e['key']: e for e in entries}
    require(len(index) == len(entries) and entries, 'Duplicate/empty model registry')
    evidence = {str(registry_path): recipe['registry_sha256']}; loaded = {}; cohorts = {}
    for e in entries:
        verify_seals(e['seal_paths'], evidence)
        for path in e['prediction_paths']:
            require(str(Path(path).resolve()) in evidence, 'Prediction not sealed before scoring')
        ip, lp = Path(e['input_path']).resolve(), Path(e['label_path']).resolve()
        for p in (ip, lp): evidence[str(p)] = digest(p)
        key = (str(ip), str(lp))
        if key not in cohorts:
            # Drop verbose context fields, retaining no feedback outside the scoring sidecar.
            inp = records(ip)
            cohorts[key] = ({u: {k: r[k] for k in ('domain','task','user_id','options','option_values','ordered')}
                              for u, r in inp.items()}, records(lp))
        inputs, labels = cohorts[key]
        loaded[e['key']] = (inputs, labels, losses(inputs, labels, e['prediction_paths']), evidence[str(ip)])
    contrasts = {}
    for e in entries:
        ref = e.get('reference_key')
        if not ref: continue
        require(ref in index, 'Missing paired reference')
        a, y, m, input_sha = loaded[e['key']]; b, yy, r, ref_sha = loaded[ref]
        require(input_sha == ref_sha and a == b and y == yy,
                'Paired contrast must have byte-identical full inputs and identical GT')
        groups = defaultdict(list)
        for uid, row in a.items():
            groups[('domain', row['domain'])].append(uid)
            groups[('task', row['domain']+'/'+row['task'])].append(uid)
        result = {}
        for (level, name), uids in sorted(groups.items()):
            uids.sort(); stats = {}
            keys = ('nll','brier','rps','expected_mae') if level == 'task' else ('nll','brier')
            for metric in keys:
                if not all(metric in m[u] and metric in r[u] for u in uids): continue
                ss = (seed + int(hashlib.sha256((level+name+metric).encode()).hexdigest()[:8],16)) % 2**32
                stats[metric] = cluster_difference([str(a[u]['user_id']) for u in uids],
                    [m[u][metric] for u in uids], [r[u][metric] for u in uids], resamples=resamples, seed=ss)
            result[level+':'+name] = stats
        contrasts[e['key']+' minus '+ref] = result
    result = {'schema':'usersim_proper_score_paired_contrasts_v1','status':'PASS','recipe':recipe,
              'contrasts':contrasts,'evidence_sha256':evidence,
              'interpretation':'All losses lower is better. Whole-user paired cluster bootstrap, question-weighted within each group. Artificially balanced cohorts measure calibration only under that sampling distribution. RPS and expected MAE are task-specific and use supplied values, which may be bin indices, not physical seconds/ratios.'}
    atomic_json(out/'comparison.json', result)
    atomic_json(out/'COMPLETE', {'status':'PASS','recipe':recipe,'evidence_sha256':evidence,
                              'comparison_sha256':digest(out/'comparison.json')})
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--registry', type=Path, required=True); p.add_argument('--out', type=Path, required=True)
    p.add_argument('--resamples', type=int, default=1000); p.add_argument('--seed', type=int, default=20261022)
    a = p.parse_args(); result = run(a.registry, a.out, resamples=a.resamples, seed=a.seed)
    print(json.dumps({'status':result['status'],'paired_contrasts':len(result['contrasts'])}))
