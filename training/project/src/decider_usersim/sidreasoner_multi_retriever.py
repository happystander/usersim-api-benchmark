"""Shared author-split protocol for Caser, GRU4Rec, and HSTU retrieval.

Independent architecture adaptations use one explicit train target per author
row and full-catalog CE. This does not claim original-paper loss reproduction.
"""
from __future__ import annotations
from collections import Counter
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import random
import time
import numpy as np
import torch
from . import sidreasoner_tiger as t
from . import sidreasoner_sasrec as shared
from .amazon_sasrec_v2 import capture_rng, restore_rng
from .sidreasoner_classic_models import CaserRetriever, GRU4RecRetriever

SCHEMA = 'sidreasoner_multi_retriever_v1'
MODELS = ('caser', 'gru4rec', 'hstu')
canonical = shared.canonical
config_hash = shared.config_hash
row_arrays = shared.row_arrays
load_author_data = shared.load_author_data
blind = shared.blind
exact_metrics = shared.exact_metrics
write_jsonl = shared.write_jsonl


@dataclass(frozen=True)
class Recipe:
    model: str = 'caser'
    hidden_dim: int = 128
    num_layers: int = 2
    num_heads: int = 2
    dropout: float = .2
    max_length: int = 10
    batch_size: int = 256
    learning_rate: float = .001
    weight_decay: float = .01
    max_epochs: int = 100
    min_epochs: int = 20
    patience: int = 15
    seed: int = 20261020
    clip_grad: float = 5.
    caser_horizontal_filters: int = 16
    caser_vertical_filters: int = 4

    def __post_init__(self):
        t.require(self.model in MODELS and self.max_length == 10
                  and 0 < self.min_epochs <= self.max_epochs and self.patience > 0
                  and self.batch_size > 0 and self.learning_rate > 0
                  and self.weight_decay >= 0 and self.clip_grad > 0
                  and self.hidden_dim > 0 and self.num_layers > 0
                  and self.num_heads > 0 and self.hidden_dim % self.num_heads == 0
                  and 0 <= self.dropout < 1 and self.caser_horizontal_filters > 0
                  and self.caser_vertical_filters > 0, 'Invalid author-split retriever recipe')


def source_identity(root):
    root = Path(root)
    names = ['src/decider_usersim/sidreasoner_multi_retriever.py',
             'scripts/train_sidreasoner_multi_retriever.py',
             'src/decider_usersim/sidreasoner_classic_models.py',
             'src/decider_usersim/sidreasoner_hstu_model.py',
             'src/decider_usersim/sidreasoner_sasrec.py',
             'scripts/train_sidreasoner_sasrec_transfer.py',
             'src/decider_usersim/amazon_sasrec_v2.py',
             'src/decider_usersim/sidreasoner_tiger.py']
    receipts = ['vendor/sidreasoner_multi_retriever_20261020/caser/provenance.json',
                'vendor/sidreasoner_multi_retriever_20261020/gru4rec/provenance.json',
                'vendor/hstu_icml24_reference_20261020/provenance.json']
    for receipt in receipts:
        names.append(receipt)
        document = t.read(root / receipt)
        file_hashes = document.get('files_sha256', document.get('files', {}))
        for name, digest in (file_hashes.items() if isinstance(file_hashes, dict) else
                             ((entry['path'], entry['sha256']) for entry in file_hashes)):
            path = Path(receipt).parent / name
            if isinstance(digest, dict):
                digest = digest.get('sha256')
            t.require(t.digest(root / path) == digest, 'Changed official retriever reference: ' + str(path))
            names.append(str(path))
    return {name: t.digest(root / name) for name in sorted(set(names))}


def train_user_mapping(train_rows):
    return {user: index + 1 for index, user in enumerate(sorted({str(row['user_id']) for row in train_rows}))}


def user_array(rows, mapping):
    return np.asarray([mapping.get(str(row['user_id']), 0) for row in rows], dtype=np.int64)


def prepare(directory, out, recipe, root):
    manifest, cat, identity, items, item_to_id, rows = load_author_data(directory)
    users = train_user_mapping(rows['train'])
    fit_items = {str(item) for row in rows['train'] for item in
                 [*row['history_item_ids'], row['target_item_id']]}
    train_keys = Counter((row['user_id'], tuple(row['history_item_ids']), row['target_item_id'])
                         for row in rows['train'])
    report = {'schema': SCHEMA, 'status': 'PASS', 'domain': manifest['domain'],
        'model': recipe.model, 'retriever_model': recipe.model, 'data_identity': identity,
        'source_sha256': source_identity(root), 'recipe': asdict(recipe), 'item_ids': items,
        'user_ids': users, 'user_mapping_policy': 'train identities only; held-out unknown ID zero',
        'counts': manifest['counts'], 'n_catalog_items': len(items),
        'n_train_seen_items': len(fit_items), 'n_train_users': len(users),
        'heldout_unknown_user_counts': {split: sum(str(row['user_id']) not in users for row in rows[split])
                                        for split in ('validation', 'test')},
        'cold_target_counts': {split: (sum(str(row['target_item_id']) not in fit_items for row in records)
                                       if split != 'test' else None) for split, records in rows.items()},
        'author_duplicate_train_query_count': sum(n - 1 for n in train_keys.values()),
        'author_cross_split_exact_query_overlap': {split: (sum((row['user_id'], tuple(row['history_item_ids']),
                    row['target_item_id']) in train_keys for row in rows[split]) if split != 'test' else None)
                    for split in ('validation', 'test')},
        'target_supervision': 'only explicit train row final target, once per epoch; full-catalog CE',
        'catalog_policy': 'unchanged full public author catalog, including cold items',
        'selection': 'validation exact-item NDCG@10, earlier epoch and fixed trial order ties',
        'adaptation': 'shared final-target full-catalog CE; not original-paper loss or training reproduction',
        'test_labels_consumed': False, 'history_window': 10,
        'seen_filter': False, 'gt_injection': False, 'primary_unit': 'exact author item ID'}
    out = Path(out).resolve(); out.mkdir(parents=True, exist_ok=True)
    path = out / 'prepared.json'
    if path.exists():
        t.require(t.read(path) == report, 'Existing retriever preparation differs')
    else:
        t.atomic(path, report)
    return report


def build_model(n_items, recipe, n_users=0):
    kwargs = dict(hidden_dim=recipe.hidden_dim, num_layers=recipe.num_layers,
                  num_heads=recipe.num_heads, max_length=recipe.max_length, dropout=recipe.dropout)
    if recipe.model == 'caser':
        return CaserRetriever(n_items, n_users=n_users,
                             horizontal_filters=recipe.caser_horizontal_filters,
                             vertical_filters=recipe.caser_vertical_filters, **kwargs)
    if recipe.model == 'gru4rec':
        return GRU4RecRetriever(n_items, **kwargs)
    from .sidreasoner_hstu_model import HSTURetriever
    return HSTURetriever(n_items, **kwargs)


def next_logits(model, histories, user_ids=None):
    return model.score_all(histories, user_ids=user_ids)


@torch.inference_mode()
def retrieve(model, query_rows, item_to_id, items, *, user_to_id=None, retriever_model=None,
             batch_size=512, k=10):
    t.require(not model.training and 0 < k <= len(items) and batch_size > 0,
              'Invalid full-catalog retrieval request')
    t.require(all(not any(name.startswith('target_') for name in row) for row in query_rows),
              'Retrieval rows must be explicitly blinded')
    sequences, labels = row_arrays(query_rows, item_to_id)
    t.require(not labels.any(), 'Retrieval cannot consume target labels')
    users = user_array(query_rows, user_to_id or {})
    device = next(model.parameters()).device; result = []
    for start in range(0, len(query_rows), batch_size):
        tensor = torch.from_numpy(sequences[start:start + batch_size]).to(device)
        user_ids = torch.from_numpy(users[start:start + batch_size]).to(device)
        scores = next_logits(model, tensor, user_ids)
        t.require(scores.shape == (len(tensor), len(items)) and bool(torch.isfinite(scores).all()),
                  'Invalid/nonfinite full-catalog scores')
        order = torch.argsort(scores, descending=True, stable=True, dim=1)[:, :k]
        values = scores.gather(1, order).float().cpu().tolist()
        for row, ids, scores_row in zip(query_rows[start:start + batch_size], order.cpu().tolist(), values):
            result.append({name: row[name] for name in ('sample_id', 'domain', 'user_id', 'split')} |
                          {'candidate_item_ids': [items[index] for index in ids],
                           'candidate_scores': scores_row, 'retriever_model': retriever_model})
    return result


def write_checkpoint(path, model, optimizer, config, progress, device):
    path = Path(path)
    t.require(not path.exists(), 'Refuse checkpoint overwrite')
    temporary = path.with_name(path.name + f'.tmp.{os.getpid()}.{time.time_ns()}')
    temporary.mkdir(parents=True, exist_ok=False)
    torch.save({name: value.detach().cpu() for name, value in model.state_dict().items()}, temporary / 'model.pt')
    torch.save({'optimizer': optimizer.state_dict(), 'rng': capture_rng(device)}, temporary / 'training_state.pt')
    t.atomic(temporary / 'config.json', config); t.atomic(temporary / 'progress.json', progress)
    for name in ('model.pt', 'training_state.pt'):
        with (temporary / name).open('rb') as stream:
            os.fsync(stream.fileno())
    t.atomic(temporary / 'COMPLETE', {'schema': SCHEMA + '_checkpoint', 'status': 'PASS',
        'files_sha256': {name: t.digest(temporary / name) for name in
                        ('model.pt', 'training_state.pt', 'config.json', 'progress.json')}})
    os.rename(temporary, path)
    return checkpoint_identity(path, config)


def checkpoint_identity(path, expected_config=None):
    path = Path(path).resolve(); marker = t.read(path / 'COMPLETE')
    t.require(marker['schema'] == SCHEMA + '_checkpoint' and marker['status'] == 'PASS',
              'Unsealed multi-retriever checkpoint')
    t.require(set(marker['files_sha256']) == {'model.pt', 'training_state.pt', 'config.json', 'progress.json'},
              'Incomplete multi-retriever checkpoint identity')
    for name, digest in marker['files_sha256'].items():
        t.require(t.digest(path / name) == digest, 'Changed multi-retriever checkpoint: ' + name)
    config = t.read(path / 'config.json')
    t.require(expected_config is None or config == expected_config, 'multi-retriever resume config differs')
    return {'path': str(path), 'complete_sha256': t.digest(path / 'COMPLETE'),
            'files_sha256': marker['files_sha256'], 'config': config,
            'progress': t.read(path / 'progress.json')}


def load_checkpoint(path, model, optimizer=None, config=None, device=None):
    identity = checkpoint_identity(path, config)
    model.load_state_dict(torch.load(Path(path) / 'model.pt', map_location='cpu', weights_only=True))
    if optimizer is not None:
        state = torch.load(Path(path) / 'training_state.pt', map_location='cpu', weights_only=False)
        optimizer.load_state_dict(state['optimizer']); restore_rng(state['rng'], device)
    return identity


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def verify_trial(directory):
    directory = Path(directory).resolve(); marker = t.read(directory / 'COMPLETE')
    t.require(marker['schema'] == SCHEMA + '_trial_seal' and marker['status'] == 'PASS',
              'Unsealed retriever hyperparameter trial')
    t.require(set(marker['files_sha256']) == {'config.json', 'prepared.json', 'trial_result.json'},
              'Incomplete retriever trial seal')
    for name, digest in marker['files_sha256'].items():
        t.require(t.digest(directory / name) == digest, 'Changed retriever trial file: ' + name)
    result = t.read(directory / 'trial_result.json'); config = t.read(directory / 'config.json')
    t.require(result['schema'] == SCHEMA + '_trial' and result['status'] == 'PASS'
              and result['test_labels_consumed'] is False
              and result['config_sha256'] == t.digest(directory / 'config.json')
              and result['prepared_sha256'] == t.digest(directory / 'prepared.json')
              and result['retriever_model'] == config['retriever_model'] == config['model'],
              'Trial was not a validation-only retriever selection')
    root = Path(__file__).resolve().parents[2]
    for name, digest in config['source_sha256'].items():
        t.require(not Path(name).is_absolute() and '..' not in Path(name).parts
                  and t.digest(root / name) == digest, 'Changed retriever runtime source: ' + name)
    identity = checkpoint_identity(result['best_checkpoint']['path'], config)
    t.require(identity == result['best_checkpoint'], 'Best trial checkpoint identity changed')
    t.require(identity['progress']['epoch'] == result['best_epoch']
              and result['best_validation_ndcg_at_10'] ==
                  identity['progress']['best_validation_ndcg_at_10'], 'Best trial epoch/metric changed')
    return result


def verify_export(directory):
    """Verify the complete validation-selected provenance chain and item ranks."""
    directory = Path(directory).resolve(); marker = t.read(directory / 'COMPLETE')
    t.require(marker['schema'] == SCHEMA + '_export' and marker['status'] == 'PASS'
              and set(marker['split_complete_sha256']) == {'validation', 'test'},
              'Unsealed multi-retriever export')
    selection_path = directory / 'selection.json'; selection = t.read(selection_path)
    t.require(t.digest(selection_path) == marker['selection_sha256']
              and selection['schema'] == SCHEMA + '_selection'
              and selection['status'] == 'PASS'
              and selection['test_labels_used_for_selection'] is False,
              'Invalid validation-only retriever selection')
    model_name = selection['retriever_model']
    trials = []
    for path, digest in selection['trial_results'].items():
        t.require(t.digest(Path(path) / 'trial_result.json') == digest, 'Changed selected trial result')
        result = verify_trial(path)
        t.require(result['retriever_model'] == model_name, 'Selection mixes retriever architectures')
        trials.append(result)
    t.require(len(trials) == 2 and {r['trial'] for r in trials} == {'lr1e3', 'lr3e4'},
              'Selection does not include both predeclared trials')
    order = {'lr1e3': 0, 'lr3e4': 1}
    winner = min(trials, key=lambda r: (-r['best_validation_ndcg_at_10'], order[r['trial']]))
    t.require(selection['selected_trial'] == winner['trial']
              and selection['selected_epoch'] == winner['best_epoch']
              and selection['selected_checkpoint'] == winner['best_checkpoint'],
              'Retrieval winner was not selected by validation NDCG@10')
    config = winner['best_checkpoint']['config']; summaries = {}
    t.require(all(r['best_checkpoint']['config']['data_identity'] == config['data_identity']
                  and r['best_checkpoint']['config']['item_ids'] == config['item_ids']
                  and r['best_checkpoint']['config']['source_sha256'] == config['source_sha256']
                  for r in trials), 'Selection trials bind different data/catalog/source')
    for split, digest in marker['split_complete_sha256'].items():
        split_dir = directory / split; seal = t.read(split_dir / 'COMPLETE')
        t.require(t.digest(split_dir / 'COMPLETE') == digest
                  and seal['schema'] == SCHEMA + '_ranking_seal' and seal['status'] == 'PASS'
                  and set(seal['files_sha256']) == {'rankings.jsonl', 'metrics.json', 'manifest.json'},
                  'Invalid sealed retrieval split')
        for name, file_digest in seal['files_sha256'].items():
            t.require(t.digest(split_dir / name) == file_digest, 'Changed retrieval split: ' + name)
        manifest = t.read(split_dir / 'manifest.json')
        t.require(manifest['schema'] == SCHEMA + '_ranking' and manifest['status'] == 'PASS'
                  and manifest['split'] == split and manifest['retriever_model'] == model_name
                  and manifest['selection_sha256'] == marker['selection_sha256']
                  and manifest['selected_checkpoint'] == winner['best_checkpoint']
                  and manifest['data_identity'] == config['data_identity']
                  and manifest['source_sha256'] == config['source_sha256']
                  and manifest['full_catalog'] is True and manifest['seen_filter'] is False
                  and manifest['gt_injection'] is False and manifest['k'] == 10,
                  'Retrieval split protocol changed')
        for prefix in ('queries', 'labels', 'catalog'):
            t.require(t.digest(Path(manifest[prefix + '_path'])) == manifest[prefix + '_sha256'],
                      'Retrieval source changed: ' + prefix)
        for name, file_digest in manifest['files_sha256'].items():
            t.require(t.digest(split_dir / name) == file_digest, 'Changed ranking payload: ' + name)
        rankings = list(t.json_rows(split_dir / 'rankings.jsonl'))
        queries = list(t.json_rows(Path(manifest['queries_path'])))
        labels = list(t.json_rows(Path(manifest['labels_path'])))
        t.require(len(rankings) == len(queries) == len(labels) == manifest['n_questions'],
                  'Incomplete retrieval query coverage')
        catalog_ids = set(config['item_ids'])
        for query, rank in zip(queries, rankings):
            t.require(all(rank.get(name) == query[name] for name in
                          ('sample_id', 'domain', 'user_id', 'split'))
                      and rank['retriever_model'] == model_name
                      and len(rank['candidate_item_ids']) == len(set(rank['candidate_item_ids'])) == 10
                      and set(rank['candidate_item_ids']) <= catalog_ids
                      and len(rank['candidate_scores']) == 10
                      and all(np.isfinite(rank['candidate_scores']))
                      and not any(name.startswith('target_') for name in rank),
                      'Retrieval item/query identity is invalid')
        metrics = t.read(split_dir / 'metrics.json')
        t.require(metrics == exact_metrics(labels, rankings), 'Retrieval exact-item metrics changed')
        summaries[split] = metrics
    return {'status': 'PASS', 'retriever_model': model_name,
            'selection': selection, 'metrics': summaries}
