"""Sealed all-C reference views for the no-RHFC component ablation.

Original source payloads retain their truthful curriculum_epoch=4 annotations.
Only the independent view has logical_training_epoch=1..4.  Candidate pools,
gold labels, TIGER scores and option positions remain bit-exact to the control;
each logical epoch reuses the corresponding control permutation. No source
file or source completion seal is rewritten, and no tokenizer is invoked.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import sys

if __package__ in (None, ''):
    _p = argparse.ArgumentParser(add_help=False)
    _p.add_argument('--project-root', default='/data2/lyq/laya_usersim/laya_usersim')
    _a, _ = _p.parse_known_args()
    sys.path[:0] = [str(Path(_a.project_root) / 'src'), str(Path(_a.project_root) / 'vendor/decider')]

import numpy as np
from decider_usersim import sidreasoner_joint_rl_data as control
from decider_usersim.sidreasoner_rank_curriculum_data import stable_record, stable_labels, _rows_hash
from decider_usersim.sidreasoner_domain_rl_var_k_data import FILES

SCHEMA = 'sidreasoner_no_rhfc_all_c_reference_cache_v1'
EPOCH_SCHEMA = 'sidreasoner_no_rhfc_all_c_reference_epoch_v1'
DOMAINS = control.DOMAINS
TRAIN_COUNTS = control.TRAIN_COUNTS
N_TRAIN = sum(TRAIN_COUNTS.values())
SCHEDULE = {epoch: {'A': 0., 'B': 0., 'C': 1.} for epoch in range(1, 5)}
SOURCE_NAME = 'src/decider_usersim/no_rhfc_data.py'
CANONICAL_MANIFEST_SHA256 = '05f0df3c0c123a7590f68afadc31b39aaf283e591672d22caaf619de86d45b60'
CANONICAL_COMPLETE_SHA256 = '3aaee255cb48525a2b64a0227ebe9b00d6138e224d355716bd1e503fa2bf9aca'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False) + '\n')
    tmp.replace(path)


def spec(path, base):
    path, base = Path(path), Path(base)
    return {'file': str(path.relative_to(base)), 'bytes': path.stat().st_size, 'sha256': digest(path)}


def _canonical(directory):
    directory = Path(directory).resolve()
    require(digest(directory / 'manifest.json') == CANONICAL_MANIFEST_SHA256,
            'Control manifest differs from the completed joint RL4 data')
    require(digest(directory / 'COMPLETE') == CANONICAL_COMPLETE_SHA256,
            'Control completion differs from the completed joint RL4 data')
    # Original strict schema, source-code closure, all source manifests, offset
    # indices, control permutations, held-out references and C text proofs.
    return control.check_data(directory, full_hashes=False)


def audit_c_sources(canonical_directory, canonical_manifest):
    """One CPU pass over all train records; no held-out label is opened."""
    directory = Path(canonical_directory)
    source_epoch = directory / canonical_manifest['epochs']['4']['directory']
    epoch4 = read(source_epoch / 'manifest.json')
    summaries = {}
    for domain in DOMAINS:
        identity = epoch4['source_caches'][domain]
        m = control._verify_source(identity, full_hashes=True)
        require(m['curriculum_epoch'] == 4 and m['curriculum_ratios'] == SCHEDULE[1]
                and m['mode_counts'] == {'A': 0, 'B': 0, 'C': TRAIN_COUNTS[domain]},
                'Original C payload is not genuinely full-C')
        proof = canonical_manifest['all_c_prompt_audits'][domain]
        audit = proof['audit']
        require(audit['status'] == 'PASS' and audit['decoded_rows'] == TRAIN_COUNTS[domain]
                and audit['forbidden_marker_hits'] == 0
                and digest(proof['path']) == proof['sha256'],
                'Original no-rank text audit is missing or changed')
        data = control.SourceDataset(identity, source_epoch)
        seen = set()
        modes, k_counts = Counter(), Counter()
        injected = 0
        for i in range(len(data)):
            r, y = data.records[i], data.rows[i]
            sid = f'{domain}:train:{i:08d}'
            control.require_gt_free(r)
            k = int(data.nopts[i])
            require(r['sample_id'] == y['sample_id'] == sid and sid not in seen
                    and r['index'] == y['index'] == i
                    and r['domain'] == y['domain'] == domain
                    and r['split'] == y['split'] == 'train', 'C source lost a canonical row')
            require(r['rank_hint_mode'] == y['rank_hint_mode'] == 'C'
                    and r['curriculum_epoch'] == y['curriculum_epoch'] == 4
                    and r['rank_hint_mask'] == y['rank_hint_mask'] == [False] * k,
                    'A rank hint or false source-epoch annotation entered all-C data')
            require(r['input_ids_sha256'] == y['student_input_sha256']
                    and y['correct_index'] == int(data.golds[i])
                    and r['n_options'] == k == len(r['candidate_tiger_scores'])
                    and 8 <= k <= 14, 'Native input, K, prior or supervision changed')
            seen.add(sid)
            modes['C'] += 1
            k_counts[k] += 1
            injected += int(y['gt_injected'])
        stable_r = _rows_hash(data.records, stable_record)
        stable_y = _rows_hash(data.rows, stable_labels)
        for epoch in range(1, 5):
            em = read(directory / canonical_manifest['epochs'][str(epoch)]['directory'] / 'manifest.json')
            old = em['source_caches'][domain]
            require(stable_r == old['unchanged_record_fields_sha256']
                    and stable_y == old['unchanged_labels_sha256'],
                    'All-C view differs from control in history, pool, order, GT or TIGER scores')
        data.close()
        summaries[domain] = {'n_questions': len(seen), 'mode_counts': dict(modes),
            'k_counts': dict(sorted(k_counts.items())), 'gt_injected_count': injected,
            'natural_gt_count': len(seen) - injected,
            'stable_record_sha256': stable_r, 'stable_label_sha256': stable_y,
            'source_payload_curriculum_epoch': 4,
            'original_no_rank_prompt_audit': deepcopy(proof)}
        print(json.dumps({'event': 'c_source_audited', 'domain': domain,
                          'n_questions': len(seen), 'GPU_or_model_calls': False}), flush=True)
    return summaries


def build_cache(out, *, canonical_directory):
    out = Path(out).resolve()
    require(not out.exists(), 'Refuse replacing an existing all-C ablation cache')
    canonical_directory = Path(canonical_directory).resolve()
    cm = _canonical(canonical_directory)
    summaries = audit_c_sources(canonical_directory, cm)
    c_dir = canonical_directory / cm['epochs']['4']['directory']
    c_epoch = read(c_dir / 'manifest.json')
    out.mkdir(parents=True, exist_ok=False)
    epochs = {}
    for epoch in range(1, 5):
        target = out / f'epoch{epoch}'
        target.mkdir()
        identities = deepcopy(c_epoch['source_caches'])
        files = {}
        for domain in DOMAINS:
            for kind in ('records', 'labels'):
                rel = identities[domain][kind + '_offsets']
                new = target / rel
                new.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(c_dir / rel, new)
                files[domain + '/' + kind + '_offsets'] = spec(new, target)
        old_coord = canonical_directory / cm['epochs'][str(epoch)]['directory'] / 'source_coordinates.npy'
        coord = target / 'source_coordinates.npy'
        shutil.copyfile(old_coord, coord)
        files['source_coordinates'] = spec(coord, target)
        require(digest(coord) == digest(old_coord), 'Control permutation was not preserved bit-exactly')
        em = {'schema': EPOCH_SCHEMA, 'status': 'PASS', 'split': 'train',
            'domain': 'joint_three_domain', 'ablation': 'no_rhfc',
            'curriculum_epoch': epoch, 'logical_training_epoch': epoch,
            'source_payload_curriculum_epoch': 4,
            'source_payload_epoch_annotations_preserved': True,
            'curriculum_ratios': SCHEDULE[epoch],
            'source_caches': identities, 'files': files,
            'domain_order': list(DOMAINS), 'domain_counts': dict(TRAIN_COUNTS),
            'n_questions': N_TRAIN, 'seed': cm['seed'],
            'mode_counts': {'A': 0, 'B': 0, 'C': N_TRAIN},
            'source_coordinates_control_epoch': epoch,
            'source_coordinates_control_sha256': digest(old_coord),
            'native_ids_bitexact_to_original_C_source': True,
            'original_pools_histories_shuffle_gold_tiger_scores_preserved': True,
            'source_summaries': summaries,
            'all_official_rows_once': True, 'extra_domain_resampling': False,
            'validation_test_rows_used': False, 'labels_rendered': False,
            'natural_sample_weight': 1., 'injected_sample_weight': .1,
            'tokenizer_files_sha256': cm['tokenizer_files_sha256']}
        write(target / 'manifest.json', em)
        write(target / 'COMPLETE', {'schema': EPOCH_SCHEMA + '_seal', 'status': 'PASS',
            'manifest_sha256': digest(target / 'manifest.json'),
            'files_sha256': {x['file']: x['sha256'] for x in files.values()}})
        epochs[str(epoch)] = {'directory': f'epoch{epoch}',
            'manifest_sha256': digest(target / 'manifest.json'),
            'complete_sha256': digest(target / 'COMPLETE')}
    manifest = {'schema': SCHEMA, 'status': 'PASS', 'split': 'train', 'ablation': 'no_rhfc',
        'domain_order': list(DOMAINS), 'domain_counts': dict(TRAIN_COUNTS),
        'n_questions': N_TRAIN, 'n_questions_per_epoch': N_TRAIN,
        'n_epochs': 4, 'total_training_presentations': N_TRAIN * 4,
        'seed': cm['seed'], 'curriculum_schedule': {str(e): v for e, v in SCHEDULE.items()},
        'epochs': epochs, 'canonical_control': {'directory': str(canonical_directory),
            'manifest_sha256': CANONICAL_MANIFEST_SHA256,
            'complete_sha256': CANONICAL_COMPLETE_SHA256},
        'source_sha256': {SOURCE_NAME: digest(__file__)},
        'original_source_sha256': cm['source_sha256'],
        'evaluation': cm['evaluation'], 'author_sources': cm['author_sources'],
        'all_c_prompt_audits': cm['all_c_prompt_audits'],
        'tokenizer_files_sha256': cm['tokenizer_files_sha256'],
        'source_payload_curriculum_epoch': 4,
        'source_payload_epoch_annotations_preserved': True,
        'all_epochs_use_complete_no_rank_C_tokens': True,
        'original_pools_histories_shuffle_gold_tiger_scores_preserved': True,
        'natural_sample_weight': 1., 'injected_sample_weight': .1,
        'validation_test_rows_used': False, 'labels_rendered': False,
        'build_train_row_audit': summaries,
        'storage': 'independent small indices referencing original sealed all-C source payloads'}
    write(out / 'manifest.json', manifest)
    write(out / 'COMPLETE', {'schema': SCHEMA + '_seal', 'status': 'PASS',
        'manifest_sha256': digest(out / 'manifest.json'),
        'epoch_complete_sha256': {k: v['complete_sha256'] for k, v in epochs.items()}})
    return check_data(out, full_hashes=False)


def check_data(directory, *, full_hashes=False):
    directory = Path(directory).resolve()
    m, seal = read(directory / 'manifest.json'), read(directory / 'COMPLETE')
    require(m['schema'] == SCHEMA and seal['schema'] == SCHEMA + '_seal'
            and m['status'] == seal['status'] == 'PASS'
            and seal['manifest_sha256'] == digest(directory / 'manifest.json')
            and m['ablation'] == 'no_rhfc' and m['n_questions'] == m['n_questions_per_epoch'] == N_TRAIN
            and m['n_epochs'] == 4 and m['total_training_presentations'] == 4 * N_TRAIN
            and m['domain_counts'] == dict(TRAIN_COUNTS) and tuple(m['domain_order']) == DOMAINS
            and m['curriculum_schedule'] == {str(e): v for e, v in SCHEDULE.items()}
            and m['source_sha256'] == {SOURCE_NAME: digest(__file__)}
            and m['source_payload_curriculum_epoch'] == 4
            and m['source_payload_epoch_annotations_preserved'] is True
            and m['all_epochs_use_complete_no_rank_C_tokens'] is True
            and m['original_pools_histories_shuffle_gold_tiger_scores_preserved'] is True
            and m['validation_test_rows_used'] is False and m['labels_rendered'] is False,
            'Invalid independent no-RHFC cache or source identity')
    canonical = Path(m['canonical_control']['directory'])
    cm = _canonical(canonical)
    require(m['canonical_control']['manifest_sha256'] == CANONICAL_MANIFEST_SHA256
            and m['canonical_control']['complete_sha256'] == CANONICAL_COMPLETE_SHA256
            and m['original_source_sha256'] == cm['source_sha256']
            and m['seed'] == cm['seed']
            and m['evaluation'] == cm['evaluation'] and m['author_sources'] == cm['author_sources'],
            'Canonical control, evaluation or train-source closure changed')
    c_epoch = read(canonical / cm['epochs']['4']['directory'] / 'manifest.json')
    for e in range(1, 5):
        info = m['epochs'][str(e)]; ep = (directory / info['directory']).resolve()
        require(ep.is_relative_to(directory) and ep.name == f'epoch{e}'
                and digest(ep / 'manifest.json') == info['manifest_sha256']
                and digest(ep / 'COMPLETE') == info['complete_sha256'] == seal['epoch_complete_sha256'][str(e)],
                'No-RHFC logical-epoch identity changed')
        em, es = read(ep / 'manifest.json'), read(ep / 'COMPLETE')
        require(em['schema'] == EPOCH_SCHEMA and es['schema'] == EPOCH_SCHEMA + '_seal'
                and es['status'] == em['status'] == 'PASS'
                and es['manifest_sha256'] == info['manifest_sha256']
                and em['logical_training_epoch'] == em['curriculum_epoch'] == e
                and em['source_payload_curriculum_epoch'] == 4
                and em['source_caches'] == c_epoch['source_caches']
                and em['curriculum_ratios'] == SCHEDULE[e]
                and em['mode_counts'] == {'A': 0, 'B': 0, 'C': N_TRAIN}
                and em['n_questions'] == N_TRAIN and em['domain_counts'] == dict(TRAIN_COUNTS)
                and em['all_official_rows_once'] and not em['extra_domain_resampling']
                and em['validation_test_rows_used'] is False and em['labels_rendered'] is False,
                'No-RHFC logical epoch changed its all-C/coverage contract')
        for fs in em['files'].values():
            f = (ep / fs['file']).resolve()
            require(f.is_relative_to(ep) and f.stat().st_size == fs['bytes']
                    and digest(f) == fs['sha256'] == es['files_sha256'][fs['file']],
                    'No-RHFC coordinate/offset payload changed')
        original_coordinates = canonical / cm['epochs'][str(e)]['directory'] / 'source_coordinates.npy'
        require(digest(ep / 'source_coordinates.npy') == digest(original_coordinates)
                == em['source_coordinates_control_sha256']
                and np.array_equal(np.load(ep / 'source_coordinates.npy', allow_pickle=False),
                                   control.shuffled_coordinates(TRAIN_COUNTS, e, m['seed'])),
                'No-RHFC control permutation was rerouted or resampled')
        for d in DOMAINS:
            identity = em['source_caches'][d]
            require(identity['curriculum_epoch'] == 4 and identity['n_questions'] == TRAIN_COUNTS[d],
                    'C source payload was falsely relabelled as another source epoch')
            control._verify_source(identity, full_hashes=full_hashes and e == 1)
    return m


verify_manifest = check_data


class JointTrainingDataset(control.JointTrainingDataset):
    def __init__(self, directory, epoch, *, full_hashes=True):
        self.directory = Path(directory).resolve()
        require(epoch in SCHEDULE, 'Logical training epoch must be 1..4')
        self.root_manifest = check_data(directory, full_hashes=full_hashes)
        self.epoch = epoch
        self.epoch_directory = self.directory / self.root_manifest['epochs'][str(epoch)]['directory']
        self.manifest = read(self.epoch_directory / 'manifest.json')
        self.source_coordinates = np.load(self.epoch_directory / 'source_coordinates.npy', mmap_mode='r', allow_pickle=False)
        self.domain_indices = self.source_coordinates[:, 0]
        self.local_indices = self.source_coordinates[:, 1]
        self.sources = {d: control.SourceDataset(self.manifest['source_caches'][d], self.epoch_directory) for d in DOMAINS}
        for name in ('lengths', 'slots', 'nopts', 'golds'):
            combined = np.empty(len(self), dtype=np.asarray(getattr(self.sources[DOMAINS[0]], name)).dtype)
            for i, d in enumerate(DOMAINS):
                mask = self.domain_indices == i
                combined[mask] = getattr(self.sources[d], name)[self.local_indices[mask]]
            setattr(self, name, combined)
        self.records = control.MappedRows(self, 'records')
        self.rows = control.MappedRows(self, 'rows')

    def __getitem__(self, index):
        item = super().__getitem__(index)
        require(item['rank_hint_mode'] == 'C' and not any(item['rank_hint_mask']),
                'No-RHFC runtime attempted to expose a rank hint')
        return {**item, 'logical_training_epoch': self.epoch, 'source_payload_curriculum_epoch': 4}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project-root', default='/data2/lyq/laya_usersim/laya_usersim')
    p.add_argument('--canonical', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--audit-only', action='store_true')
    p.add_argument('--full-hashes', action='store_true')
    a = p.parse_args()
    m = check_data(a.out, full_hashes=a.full_hashes) if a.audit_only else build_cache(a.out, canonical_directory=a.canonical)
    print(json.dumps({'status': 'PASS', 'out': str(Path(a.out).resolve()),
        'schema': m['schema'], 'n_questions_per_epoch': N_TRAIN,
        'logical_epochs': 4, 'GPU_or_model_calls': False}), flush=True)


if __name__ == '__main__':
    main()
