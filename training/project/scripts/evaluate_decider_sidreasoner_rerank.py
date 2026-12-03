#!/usr/bin/env python3
"""Score unchanged author SID candidate groups using SFT4375 or existing RL2084.

Only inference and CPU evidence auditing are exposed. Metrics belong to the
independent SID-aware report. Existing Amazon RL2084 is not certified disjoint
from the author split; SFT4375 is the control without that Amazon candidate RL.
The frozen inference engine is loaded privately, preserving its full checkpoint
and per-rank journal checks without editing its historical source.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'src'), str(ROOT / 'vendor/decider')]
from decider_usersim.amazon_natural_rerank import NaturalRerankDataset, require

SCHEMA = 'decider_sidreasoner_probability_rerank_v1'
CANDIDATE_UNIT = 'author_semantic_id_group'
POLICY_METADATA = {
    'sft4375': {'rl_overlap_status': 'not_applicable_sft_no_amazon_candidate_rl',
                'compared_policy_role': 'clean_sft_control'},
    'rl2084': {'rl_overlap_status': 'not_provably_disjoint',
               'compared_policy_role': 'existing_rl_with_overlap_caveat'},
}


class SidInferenceDataset(NaturalRerankDataset):
    def __init__(self, directory, *, verify_hashes=True):
        super().__init__(directory, verify_hashes=verify_hashes)
        verify_sid_dataset(self)


def verify_sid_dataset(dataset):
    manifest = dataset.manifest
    require(manifest.get('candidate_unit') == CANDIDATE_UNIT
            and manifest.get('requested_k') == 10
            and manifest.get('temperature') == 1.0,
            'SID inference requires the unchanged natural beam-10 class pool')
    for row in dataset.rows:
        groups = row.get('candidate_sid_item_groups')
        require(row.get('candidate_unit') == CANDIDATE_UNIT
                and row.get('requested_k') == row.get('n_options') == 10
                and isinstance(groups, list) and len(groups) == 10
                and all(isinstance(group, list) and group and len(group) == len(set(group)) for group in groups)
                and len({item for group in groups for item in group}) == sum(map(len, groups)),
                'An official SID class lost aliases or changed its natural candidate pool')
        require(row.get('history_start_index') == 0
                and row.get('history_available_count') == row.get('history_kept_count')
                and 0 <= row['history_kept_count'] <= 10,
                'The complete author-provided history window must be retained')
    return dataset


def expected_metadata(policy):
    require(policy in POLICY_METADATA, 'Only the fixed SFT4375/RL2084 policies are allowed')
    return {'candidate_unit': CANDIDATE_UNIT, 'author_history_limit': 10,
            'metric_definition': 'author_sid_exact_match', **POLICY_METADATA[policy]}


def bind_protocol_config(config):
    """Bind protocol fields before the frozen engine hashes/writes its config."""
    require(config.get('schema') == SCHEMA, 'Wrong SID scoring schema')
    for key, expected in expected_metadata(config.get('policy')).items():
        require(key not in config or config[key] == expected, 'Conflicting SID protocol metadata: ' + key)
        config[key] = expected
    return config


def verify_protocol_config(config):
    require(config.get('schema') == SCHEMA, 'Wrong SID scoring schema')
    for key, expected in expected_metadata(config.get('policy')).items():
        require(key in config and config[key] == expected, 'Missing or altered SID protocol metadata: ' + key)
    require(set(config.get('source_sha256', {})) == set(SOURCES), 'SID scoring source closure changed')
    return config


def _load_engine():
    path = ROOT / 'scripts/evaluate_decider_amazon_natural_rerank_four_gpu.py'
    spec = importlib.util.spec_from_file_location('_sidreasoner_probability_engine_v1', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


impl = _load_engine()
POLICIES = impl.POLICIES  # Exact original paths, steps, epochs, seen counts and provenance.
verify_policy = impl.verify_policy
SOURCES = tuple(dict.fromkeys((*impl.SOURCES,
    'scripts/evaluate_decider_sidreasoner_rerank.py',
    'scripts/sidreasoner_reproduction_common.py',
    'scripts/build_decider_sidreasoner_cache.py',
    'src/decider_usersim/sidreasoner_rerank.py')))
_engine_audit = impl.audit_evaluation
_base_hash = impl.common.json_hash


def protocol_hash(config):
    return _base_hash(bind_protocol_config(config))


def audit_evaluation(out, dataset=None):
    out = Path(out).resolve()
    config = verify_protocol_config(impl.read(out / 'run_config.json'))
    dataset = dataset if dataset is not None else SidInferenceDataset(config['data'])
    verify_sid_dataset(dataset)
    return _engine_audit(out, dataset)


# A private proxy supplies one explicit config-binding hook before fingerprinting.
# It does not mutate the shared benchmark module or any historical source file.
impl.common = SimpleNamespace(**vars(impl.common))
impl.common.json_hash = protocol_hash
impl.SCHEMA = SCHEMA
impl.SOURCES = SOURCES
impl.NaturalRerankDataset = SidInferenceDataset
impl.audit_evaluation = audit_evaluation


def parse_args(argv=None):
    values = list(sys.argv[1:] if argv is None else argv)
    if values and values[0] == 'metrics':
        raise SystemExit('SID labels require report_sidreasoner_tiger_decider.py; this wrapper exposes evaluate and audit only.')
    args = impl.parse_args(values)
    require(args.command in ('evaluate', 'audit'), 'Only evaluate/audit are supported')
    return args


def main(argv=None):
    values = list(sys.argv[1:] if argv is None else argv)
    parse_args(values)
    return impl.main(values)


if __name__ == '__main__':
    main()
