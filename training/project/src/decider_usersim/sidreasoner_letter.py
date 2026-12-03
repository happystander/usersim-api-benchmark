"""LETTER-TIGER adaptation for unchanged SIDReasoner author splits.

Independent implementation of the author's hierarchical RQ tokenizer, train-fit
collaborative contrastive regularizer, within-cluster code diversity objective,
and temperature-scaled generative ranking CE. This is not an exact paper-score
reproduction: semantic extractor, catalog size and training schedule differ.
"""
from __future__ import annotations
from collections import defaultdict
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import time

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import MiniBatchKMeans
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer, T5Config, T5ForConditionalGeneration

from . import sidreasoner_sasrec as s
from . import sidreasoner_tiger as t

SCHEMA = 'sidreasoner_multi_retriever_v1'
MODEL = 'letter'
OFFICIAL_REPO = 'https://github.com/HonghuiBao2000/LETTER'
OFFICIAL_COMMIT = '8d0154e28de37dbb6e24871c508ad8ddb1921cda'
SEMANTIC_MODEL = '/data1/public/models/all-MiniLM-L6-v2'
TRIALS = {'lr1e3': .001, 'lr3e4': .0003}


@dataclass(frozen=True)
class TokenizerRecipe:
    codebooks: int = 4
    codes: int = 256
    latent_dim: int = 128
    hidden_dims: tuple = (512, 256)
    alpha: float = .01
    beta: float = .0001
    commitment: float = .25
    n_clusters: int = 10
    learning_rate: float = .001
    weight_decay: float = .0001
    batch_size: int = 256
    max_epochs: int = 500
    min_epochs: int = 100
    patience: int = 50
    sinkhorn_epsilon: float = .003
    sinkhorn_iterations: int = 50
    seed: int = 20261020

    def __post_init__(self):
        t.require(self.codebooks > 0 and self.codes >= self.n_clusters * 2 and
                  self.n_clusters >= 2 and self.latent_dim > 0 and self.batch_size > 1 and
                  0 < self.min_epochs <= self.max_epochs and self.patience > 0,
                  'Invalid LETTER tokenizer recipe')


@dataclass(frozen=True)
class Recipe:
    hidden_dim: int = 128
    head_dim: int = 64
    heads: int = 6
    encoder_layers: int = 4
    decoder_layers: int = 4
    feedforward_dim: int = 1024
    dropout: float = .1
    temperature: float = .7
    learning_rate: float = .001
    weight_decay: float = .01
    batch_size: int = 128
    max_epochs: int = 100
    min_epochs: int = 20
    patience: int = 15
    seed: int = 20261020
    clip_grad: float = 5.
    beam_size: int = 10

    def __post_init__(self):
        t.require(self.temperature > 0 and self.learning_rate > 0 and self.batch_size > 0 and
                  0 < self.min_epochs <= self.max_epochs and self.patience > 0 and self.beam_size >= 10,
                  'Invalid LETTER generation recipe')


def source_identity(root):
    root = Path(root)
    names = ['src/decider_usersim/sidreasoner_letter.py',
             'scripts/train_sidreasoner_letter_transfer.py',
             'docs/sidreasoner_letter_provenance_20261020.md',
             'src/decider_usersim/sidreasoner_sasrec.py',
             'scripts/train_sidreasoner_sasrec_transfer.py',
             'src/decider_usersim/amazon_sasrec_v2.py',
             'src/decider_usersim/sidreasoner_tiger.py']
    # The upstream snapshot is provenance evidence, not imported runtime code.
    names += [str(path.relative_to(root)) for path in sorted((root / 'vendor/LETTER').rglob('*.py'))]
    names += ['vendor/LETTER/README.md']
    return {name: t.digest(root / name) for name in names}


def semantic_identity(path=SEMANTIC_MODEL):
    path = Path(path).resolve()
    names = ('config.json', 'model.safetensors', 'tokenizer.json', 'tokenizer_config.json',
             'special_tokens_map.json', 'vocab.txt', 'modules.json', '1_Pooling/config.json')
    return {'path': str(path), 'files_sha256': {name: t.digest(path / name) for name in names},
            'pooling': 'attention-mask mean pooling then L2 normalization', 'max_tokens': 256,
            'fields': ['public author catalog title'], 'heldout_interactions_used': False}


def cf_identity(selection_path, data_identity, items):
    selection_path = Path(selection_path).resolve(); selection = t.read(selection_path)
    t.require(selection['schema'] == s.SCHEMA + '_selection' and selection['status'] == 'PASS' and
              selection['test_labels_used_for_selection'] is False,
              'LETTER CF source must be validation-selected train-fit SASRec')
    cp = s.checkpoint_identity(selection['selected_checkpoint']['path'])
    t.require(cp == selection['selected_checkpoint'] and cp['config']['data_identity'] == data_identity and
              cp['config']['item_ids'] == items and cp['config']['source_sha256'] == s.source_identity(
                  Path(__file__).resolve().parents[2]), 'SASRec CF data/item/code identity differs')
    # Verify the trial-result seals cited by the selection, including the winning file.
    t.require(selection['trial_results'], 'Missing validation-only SASRec trial provenance')
    trials = []
    for trial_dir, sha in selection['trial_results'].items():
        trial_dir = Path(trial_dir)
        t.require(t.digest(trial_dir / 'trial_result.json') == sha, 'CF trial result changed')
        marker = t.read(trial_dir / 'COMPLETE')
        for name, digest in marker['files_sha256'].items():
            t.require(t.digest(trial_dir / name) == digest, 'CF trial seal changed')
        trial = t.read(trial_dir / 'trial_result.json')
        t.require(trial['test_labels_consumed'] is False, 'CF was selected using test labels')
        trial_config = t.read(trial_dir / 'config.json')
        t.require(trial_config['data_identity'] == data_identity and trial_config['item_ids'] == items and
                  trial_config['source_sha256'] == cp['config']['source_sha256'],
                  'CF candidate trials use different data or code')
        t.require(s.checkpoint_identity(trial['best_checkpoint']['path'], trial_config) ==
                  trial['best_checkpoint'], 'CF candidate trial checkpoint changed')
        trials.append(trial)
    t.require(len(trials) == 2 and {trial['trial'] for trial in trials} == set(TRIALS),
              'CF selection must cover both fixed SASRec learning rates')
    winner = min(trials, key=lambda trial: (-trial['best_validation_ndcg_at_10'],
                                           list(TRIALS).index(trial['trial'])))
    t.require(selection['selected_trial'] == winner['trial'] and
              selection['selected_epoch'] == winner['best_epoch'] and cp == winner['best_checkpoint'],
              'CF checkpoint is not the validation-only winner')
    return {'selection_path': str(selection_path), 'selection_sha256': t.digest(selection_path),
            'selected_checkpoint': cp, 'fit_interactions': 'explicit author training rows only',
            'heldout_interactions_fitted': False}


def prepare(data_dir, out, recipe, tokenizer_recipe, root, *, cf_selection=None,
            semantic_model=SEMANTIC_MODEL):
    manifest, cat, identity, items, _, rows = s.load_author_data(data_dir)
    report = {'schema': SCHEMA + '_letter_preparation', 'status': 'PASS',
        'retriever_model': MODEL, 'domain': manifest['domain'], 'data_identity': identity,
        'item_ids': items, 'counts': manifest['counts'], 'source_sha256': source_identity(root),
        'recipe': asdict(recipe), 'tokenizer_recipe': asdict(tokenizer_recipe),
        'semantic_model': semantic_identity(semantic_model),
        'cf_selection_path': str(Path(cf_selection).resolve()) if cf_selection else None,
        'cf_ready': bool(cf_selection and (Path(cf_selection)).exists()),
        'test_labels_consumed': False, 'seen_filter': False, 'gt_injection': False,
        'supervision': 'one explicit final target per author training row; no merged windows',
        'metadata_policy': 'full public catalog titles; no heldout interaction fitting',
        'selection': 'full validation exact-item NDCG@10 only',
        'history_window': 10, 'primary_unit': 'exact author item ID; no SID-alias credit'}
    if report['cf_ready']:
        report['collaborative_source'] = cf_identity(cf_selection, identity, items)
    report = json.loads(json.dumps(report))
    out = Path(out).resolve(); out.mkdir(parents=True, exist_ok=True)
    # A deferred prepare must be explicitly refreshed once its dependency is ready.
    path = out / 'prepared.json'
    if path.exists():
        old = t.read(path)
        t.require(old == report, 'LETTER preparation changed; use a new output directory')
    else:
        t.atomic(path, report)
    return report


@torch.inference_mode()
def title_embeddings(cat, items, *, model_path=SEMANTIC_MODEL, device='cpu', batch_size=128):
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModel.from_pretrained(model_path, local_files_only=True).to(device).eval()
    arrays = []
    for start in range(0, len(items), batch_size):
        texts = [cat['items'][item]['title'] or '[no title]' for item in items[start:start + batch_size]]
        values = tokenizer(texts, max_length=256, truncation=True, padding=True, return_tensors='pt').to(device)
        states = model(**values).last_hidden_state.float()
        mask = values['attention_mask'].unsqueeze(-1)
        pooled = (states * mask).sum(1) / mask.sum(1).clamp_min(1)
        arrays.append(F.normalize(pooled, dim=-1).cpu().numpy())
    del model
    result = np.concatenate(arrays).astype(np.float32)
    t.require(np.isfinite(result).all() and result.shape[0] == len(items), 'Invalid semantic embeddings')
    return result


def balanced_clusters(embeddings, n_clusters, seed):
    """Capacity-balanced codebook clusters; every cluster has >=2 code tokens.

    Exact minimum-cost assignments to equal-capacity centroid slots replace
    upstream's optional k_means_constrained dependency without changing the
    within-cluster contrastive diversity objective.
    """
    values = np.asarray(embeddings, dtype=np.float32)
    t.require(len(values) >= 2 * n_clusters, 'Diversity clusters need at least two tokens each')
    km = MiniBatchKMeans(n_clusters=n_clusters, random_state=seed, n_init=3, batch_size=256)
    km.fit(values); centers = km.cluster_centers_
    slots = np.arange(len(values)) % n_clusters
    for _ in range(3):
        costs = ((values[:, None, :] - centers[slots][None, :, :]) ** 2).sum(-1)
        rows, cols = linear_sum_assignment(costs)
        labels = np.empty(len(values), dtype=np.int64); labels[rows] = slots[cols]
        centers = np.stack([values[labels == cluster].mean(0) for cluster in range(n_clusters)])
    return labels


def diversity_loss(quantized, embeddings, indices, clusters):
    """Author objective: predict a random OTHER code in the same code cluster."""
    t.require(len(indices) == len(quantized), 'Diversity batch mismatch')
    eligible = clusters[None, :].eq(clusters[indices, None])
    eligible.scatter_(1, indices[:, None], False)
    t.require(bool(eligible.any(-1).all()), 'Singleton diversity cluster')
    # Uniform random non-self member per example, sampled in one device call.
    # A Python loop with torch.where per item would synchronize CUDA hundreds
    # of times in every RQ minibatch without changing the objective.
    positives = torch.multinomial(eligible.float(), 1).squeeze(-1)
    logits = quantized @ embeddings.T
    logits = logits.scatter(1, indices[:, None], -1e9)
    return F.cross_entropy(logits, positives)


def sinkhorn_indices(distances, epsilon, iterations):
    """Balanced minibatch assignment in log space (upstream's last RQ level)."""
    span = (distances.max() - distances.min()).clamp_min(1e-5)
    scores = -2 * (distances - distances.min()) / (span * epsilon)
    log_q = scores.double()
    for _ in range(iterations):
        log_q = log_q - torch.logsumexp(log_q, dim=0, keepdim=True)
        log_q = log_q - torch.logsumexp(log_q, dim=1, keepdim=True)
    return log_q.argmax(-1)


class LETTERTokenizer(nn.Module):
    def __init__(self, semantic_dim, recipe):
        super().__init__(); self.recipe = recipe
        dims = [semantic_dim, *recipe.hidden_dims, recipe.latent_dim]
        def mlp(sizes):
            layers = []
            for i, (inp, out) in enumerate(zip(sizes, sizes[1:])):
                layers.append(nn.Linear(inp, out))
                if i < len(sizes) - 2: layers.append(nn.ReLU())
            return nn.Sequential(*layers)
        self.encoder = mlp(dims); self.decoder = mlp(dims[::-1])
        self.codebooks = nn.ParameterList([
            nn.Parameter(torch.randn(recipe.codes, recipe.latent_dim) * .02)
            for _ in range(recipe.codebooks)])

    @torch.no_grad()
    def initialize(self, semantic):
        residual = self.encoder(semantic)
        t.require(len(residual) >= self.recipe.codes, 'Catalog smaller than codebook')
        for level, codebook in enumerate(self.codebooks):
            km = MiniBatchKMeans(n_clusters=self.recipe.codes, n_init=3, max_iter=100,
                batch_size=min(1024, len(residual)), random_state=self.recipe.seed + level)
            km.fit(residual.cpu().numpy()); codebook.copy_(torch.from_numpy(km.cluster_centers_).to(codebook))
            indices = torch.cdist(residual, codebook).argmin(-1)
            residual = residual - codebook[indices]

    def quantize(self, semantic, *, clusters=None, balanced=False):
        residual = self.encoder(semantic); total = torch.zeros_like(residual)
        indices_all, rq_losses, diversity_losses = [], [], []
        for level, codebook in enumerate(self.codebooks):
            distances = (residual.square().sum(-1, keepdim=True) + codebook.square().sum(-1)[None]
                         - 2 * residual @ codebook.T)
            indices = (sinkhorn_indices(distances.detach(), self.recipe.sinkhorn_epsilon,
                        self.recipe.sinkhorn_iterations) if balanced and
                        level == len(self.codebooks) - 1 and self.recipe.sinkhorn_epsilon > 0
                       else distances.argmin(-1))
            selected = codebook[indices]
            diversity = (diversity_loss(selected, codebook, indices, clusters[level]) if clusters is not None
                         else selected.new_zeros(()))
            loss = F.mse_loss(selected, residual.detach()) + self.recipe.commitment * F.mse_loss(
                selected.detach(), residual) + self.recipe.beta * diversity
            quantized = residual + (selected - residual).detach()
            total = total + quantized; residual = residual - quantized
            indices_all.append(indices); rq_losses.append(loss); diversity_losses.append(diversity)
        return total, torch.stack(indices_all, -1), torch.stack(rq_losses).mean(), torch.stack(diversity_losses).mean()

    def objective(self, semantic, cf, clusters):
        quantized, indices, rq_loss, diversity = self.quantize(semantic, clusters=clusters, balanced=True)
        reconstruction = F.mse_loss(self.decoder(quantized), semantic)
        cf_loss = F.cross_entropy(quantized @ cf.T, torch.arange(len(semantic), device=semantic.device))
        total = reconstruction + rq_loss + self.recipe.alpha * cf_loss
        return total, {'reconstruction': reconstruction, 'rq': rq_loss, 'cf': cf_loss,
                       'diversity': diversity}, indices


@torch.no_grad()
def code_catalog(model, semantic, items):
    """GT-free deterministic code assignment; SID collisions remain explicit."""
    codes = model.quantize(semantic)[1].cpu().numpy()
    result = {item: tuple(map(int, row)) for item, row in zip(items, codes)}
    groups = defaultdict(list)
    for item, code in result.items(): groups[code].append(item)
    return result, {'n_items': len(items), 'n_generated_sids': len(groups),
        'collision_items': sum(len(group) for group in groups.values() if len(group) > 1),
        'excess_alias_items': len(items) - len(groups),
        'max_collision_group_size': max(map(len, groups.values())),
        'alias_policy': 'equal generated-code score; deterministic author item-ID tie order; no alias credit'}


def encode_catalog(codes, recipe):
    groups = defaultdict(list); children = defaultdict(set)
    for item in sorted(codes):
        sequence = tuple(3 + level * recipe.codes + code for level, code in enumerate(codes[item]))
        groups[sequence].append(item)
        for i, token in enumerate((*sequence, t.EOS)): children[sequence[:i]].add(token)
    return {'item_codes': {item: tuple(3 + level * recipe.codes + code for level, code in enumerate(code))
                           for item, code in codes.items()},
            'code_items': dict(groups), 'children': {key: sorted(value) for key, value in children.items()},
            'vocab_size': 3 + recipe.codes * recipe.codebooks, 'code_length': recipe.codebooks}


def collate(rows, cat, *, labeled=True):
    values = [[token for item in row['history_item_ids'] for token in cat['item_codes'][str(item)]] for row in rows]
    t.require(all(values), 'Empty LETTER history')
    inputs = torch.full((len(rows), max(map(len, values))), t.PAD, dtype=torch.long)
    for i, value in enumerate(values): inputs[i, :len(value)] = torch.tensor(value)
    labels = None
    if labeled:
        targets = [[*cat['item_codes'][str(row['target_item_id'])], t.EOS] for row in rows]
        labels = torch.tensor(targets, dtype=torch.long)
    return inputs, labels


class LETTERGenerator(nn.Module):
    def __init__(self, vocab_size, recipe):
        super().__init__(); self.recipe = recipe
        self.transformer = T5ForConditionalGeneration(T5Config(vocab_size=vocab_size,
            d_model=recipe.hidden_dim, d_kv=recipe.head_dim, d_ff=recipe.feedforward_dim,
            num_layers=recipe.encoder_layers, num_decoder_layers=recipe.decoder_layers,
            num_heads=recipe.heads, dropout_rate=recipe.dropout, feed_forward_proj='relu',
            pad_token_id=t.PAD, decoder_start_token_id=t.BOS, eos_token_id=t.EOS,
            tie_word_embeddings=True, use_cache=False))

    def forward(self, inputs, labels):
        decoder = labels.new_full(labels.shape, t.PAD); decoder[:, 0] = t.BOS
        decoder[:, 1:] = labels[:, :-1].clamp_min(t.PAD)
        logits = self.transformer(input_ids=inputs, attention_mask=inputs.ne(t.PAD),
            decoder_input_ids=decoder, use_cache=False).logits
        # Exactly the author's ranking_loss: CE(lm_logits / temperature, labels).
        return F.cross_entropy((logits / self.recipe.temperature).reshape(-1, logits.size(-1)),
                               labels.reshape(-1), ignore_index=-100)


@torch.inference_mode()
def retrieve(model, query_rows, cat, *, batch_size=64, k=10):
    t.require(not model.training and batch_size > 0 and k == 10 and len(cat['code_items']) >= k,
              'Invalid LETTER retrieval mode/catalog')
    t.require(all(not any(name.startswith('target_') for name in row) for row in query_rows),
              'LETTER ranking must receive GT-blind query rows')
    device = next(model.parameters()).device; result = []
    beam = max(k, model.recipe.beam_size)
    t.require(beam <= len(cat['code_items']), 'Beam larger than generated-code catalog')
    for start in range(0, len(query_rows), batch_size):
        rows = query_rows[start:start + batch_size]
        inputs, _ = collate(rows, cat, labeled=False); inputs = inputs.to(device)
        def allowed(batch_id, sequence):
            return cat['children'].get(tuple(sequence.tolist()[1:]), [t.EOS])
        generated = model.transformer.generate(input_ids=inputs, attention_mask=inputs.ne(t.PAD),
            num_beams=beam, num_return_sequences=beam, max_new_tokens=cat['code_length'] + 1,
            prefix_allowed_tokens_fn=allowed, length_penalty=0., early_stopping=True,
            do_sample=False, renormalize_logits=False, use_cache=True,
            return_dict_in_generate=True, output_scores=True)
        for offset, row in enumerate(rows):
            candidates = []
            for rank in range(beam):
                ix = offset * beam + rank
                seq = generated.sequences[ix].tolist()[1:]
                t.require(t.EOS in seq, 'LETTER beam lacks EOS')
                code = tuple(seq[:seq.index(t.EOS)])
                t.require(code in cat['code_items'], 'LETTER generated out-of-catalog code')
                score = float(generated.sequences_scores[ix])
                t.require(np.isfinite(score), 'Nonfinite LETTER beam score')
                for item in cat['code_items'][code]: candidates.append((score, item))
            candidates.sort(key=lambda value: (-value[0], value[1]))
            ids, scores, seen = [], [], set()
            for score, item in candidates:
                if item not in seen:
                    ids.append(item); scores.append(score); seen.add(item)
                if len(ids) == k: break
            t.require(len(ids) == k, 'Not enough unique actual items from LETTER beam')
            result.append({name: row[name] for name in ('sample_id', 'domain', 'user_id', 'split')} |
                          {'candidate_item_ids': ids, 'candidate_scores': scores, 'retriever_model': MODEL})
    return result


def save_checkpoint(path, model, optimizer, config, progress, device):
    path = Path(path); t.require(not path.exists(), 'Refuse LETTER checkpoint overwrite')
    temp = path.with_name(path.name + f'.tmp.{os.getpid()}.{time.time_ns()}'); temp.mkdir(parents=True)
    torch.save({key: value.detach().cpu() for key, value in model.state_dict().items()}, temp / 'model.pt')
    torch.save({'optimizer': optimizer.state_dict(), 'rng': t.capture_rng(device)}, temp / 'training_state.pt')
    t.atomic(temp / 'config.json', config); t.atomic(temp / 'progress.json', progress)
    names = ('model.pt', 'training_state.pt', 'config.json', 'progress.json')
    for name in names:
        with (temp / name).open('rb') as stream: os.fsync(stream.fileno())
    t.atomic(temp / 'COMPLETE', {'schema': SCHEMA + '_checkpoint', 'status': 'PASS',
                               'files_sha256': {name: t.digest(temp / name) for name in names}})
    os.rename(temp, path)
    return checkpoint_identity(path, config)


def checkpoint_identity(path, config=None):
    path = Path(path).resolve(); marker = t.read(path / 'COMPLETE')
    names = {'model.pt', 'training_state.pt', 'config.json', 'progress.json'}
    t.require(marker['schema'] == SCHEMA + '_checkpoint' and marker['status'] == 'PASS' and
              set(marker['files_sha256']) == names, 'Invalid LETTER checkpoint seal')
    for name, sha in marker['files_sha256'].items():
        t.require(t.digest(path / name) == sha, 'LETTER checkpoint changed: ' + name)
    stored = t.read(path / 'config.json'); t.require(config is None or stored == config, 'LETTER checkpoint config differs')
    return {'path': str(path), 'complete_sha256': t.digest(path / 'COMPLETE'),
            'files_sha256': marker['files_sha256'], 'config': stored, 'progress': t.read(path / 'progress.json')}


def load_checkpoint(path, model, optimizer=None, config=None, device=None):
    identity = checkpoint_identity(path, config)
    model.load_state_dict(torch.load(Path(path) / 'model.pt', weights_only=True, map_location='cpu'))
    if optimizer is not None:
        state = torch.load(Path(path) / 'training_state.pt', weights_only=False, map_location='cpu')
        optimizer.load_state_dict(state['optimizer']); t.restore_rng(state['rng'], device)
    return identity


def verify_tokenizer(out):
    out = Path(out).resolve(); marker = t.read(out / 'COMPLETE')
    t.require(marker['schema'] == SCHEMA + '_letter_tokenizer' and marker['status'] == 'PASS',
              'LETTER tokenizer is not sealed')
    for name, sha in marker['files_sha256'].items():
        t.require(t.digest(out / name) == sha, 'LETTER tokenizer artifact changed: ' + name)
    result = t.read(out / 'tokenizer_result.json'); config = t.read(out / 'config.json')
    t.require(result['source_sha256'] == config['source_sha256'] == source_identity(
        Path(__file__).resolve().parents[2]), 'LETTER tokenizer source closure changed')
    cp = checkpoint_identity(result['best_checkpoint']['path'], config)
    t.require(cp == result['best_checkpoint'], 'LETTER tokenizer best checkpoint changed')
    current_cf = cf_identity(config['collaborative_source']['selection_path'],
                             config['data_identity'], config['item_ids'])
    t.require(current_cf == config['collaborative_source'] == result['collaborative_source'],
              'LETTER collaborative source changed')
    t.require(semantic_identity(config['semantic_model']['path']) == config['semantic_model'],
              'LETTER semantic model changed')
    codes = t.read(out / 'codes.json')
    t.require(list(sorted(codes)) == config['item_ids'], 'LETTER tokenizer item alignment differs')
    recipe = TokenizerRecipe(**config['recipe'])
    t.require(all(len(code) == recipe.codebooks and all(isinstance(value, int) and
                  0 <= value < recipe.codes for value in code) for code in codes.values()),
              'LETTER tokenizer code is outside its hierarchical codebooks')
    return result


def verify_trial(out):
    out = Path(out).resolve(); marker = t.read(out / 'COMPLETE')
    t.require(marker['schema'] == SCHEMA + '_trial_seal' and marker['status'] == 'PASS', 'Unsealed LETTER trial')
    for name, sha in marker['files_sha256'].items():
        t.require(t.digest(out / name) == sha, 'LETTER trial artifact changed: ' + name)
    result = t.read(out / 'trial_result.json'); config = t.read(out / 'config.json')
    t.require(result['retriever_model'] == MODEL and result['test_labels_consumed'] is False and
              config['source_sha256'] == source_identity(Path(__file__).resolve().parents[2]),
              'Invalid LETTER training-only selection/source')
    cp = checkpoint_identity(result['best_checkpoint']['path'], config)
    t.require(cp == result['best_checkpoint'],
              'LETTER selected checkpoint differs')
    t.require(result['trial'] == config['trial'] and config['trial'] in TRIALS and
              config['recipe']['learning_rate'] == TRIALS[config['trial']] and
              result['best_epoch'] == cp['progress']['epoch'] == cp['progress']['best_epoch'] and
              result['best_validation_ndcg_at_10'] == cp['progress']['best_validation_ndcg_at_10'],
              'LETTER trial best-epoch/config identity differs')
    history = result['history']
    winner = min(history, key=lambda entry: (-entry['validation']['ndcg_at_10'], entry['epoch']))
    t.require(result['best_epoch'] == winner['epoch'] and
              result['best_validation_ndcg_at_10'] == winner['validation']['ndcg_at_10'],
              'LETTER trial epoch was not selected by validation')
    t.require(result['config_sha256'] == t.digest(out / 'config.json'), 'LETTER trial config hash differs')
    verify_tokenizer(config['tokenizer_dir'])
    t.require(config['tokenizer_complete_sha256'] == t.digest(Path(config['tokenizer_dir']) / 'COMPLETE'),
              'LETTER trial tokenizer seal differs')
    return result


def verify_export(out):
    out = Path(out).resolve(); marker = t.read(out / 'COMPLETE'); selected = t.read(out / 'selection.json')
    t.require(marker['schema'] == SCHEMA + '_export' and marker['status'] == 'PASS' and
              marker['selection_sha256'] == t.digest(out / 'selection.json') and
              selected['retriever_model'] == MODEL and selected['test_labels_used_for_selection'] is False,
              'Invalid LETTER export/selection seal')
    t.require(set(marker['split_complete_sha256']) == {'validation', 'test'},
              'LETTER export must contain both heldout splits')
    t.require(len(selected['trial_results']) == 2, 'LETTER selection needs both fixed trials')
    trials = []
    for path, sha in selected['trial_results'].items():
        t.require(t.digest(Path(path) / 'trial_result.json') == sha, 'LETTER trial selection changed')
        trials.append(verify_trial(path))
    t.require({trial['trial'] for trial in trials} == set(TRIALS), 'Unexpected LETTER search trials')
    winner = min(trials, key=lambda trial: (-trial['best_validation_ndcg_at_10'],
                                          list(TRIALS).index(trial['trial'])))
    t.require(selected['selected_trial'] == winner['trial'] and
              selected['selected_epoch'] == winner['best_epoch'] and
              selected['selected_checkpoint'] == winner['best_checkpoint'],
              'LETTER export selection is not the validation winner')
    config = winner['best_checkpoint']['config']
    t.require(all(trial['best_checkpoint']['config']['data_identity'] == config['data_identity'] and
                  trial['best_checkpoint']['config']['item_ids'] == config['item_ids'] and
                  trial['best_checkpoint']['config']['tokenizer_complete_sha256'] ==
                  config['tokenizer_complete_sha256'] for trial in trials),
              'LETTER search trials have different data/tokenizer provenance')
    data = Path(config['data_identity']['path']); author_manifest = t.read(data / 'manifest.json')
    t.require(t.digest(data / 'manifest.json') == config['data_identity']['manifest_sha256'] and
              t.digest(data / 'COMPLETE') == config['data_identity']['complete_sha256'],
              'LETTER author data identity changed')
    items = set(config['item_ids'])
    for split, sha in marker['split_complete_sha256'].items():
        t.require(t.digest(out / split / 'COMPLETE') == sha, 'LETTER split seal changed')
        seal = t.read(out / split / 'COMPLETE')
        t.require(seal['schema'] == SCHEMA + '_ranking_seal' and seal['status'] == 'PASS' and
                  set(seal['files_sha256']) == {'rankings.jsonl', 'metrics.json', 'manifest.json'},
                  'Invalid LETTER ranking seal')
        for name, expected in seal['files_sha256'].items():
            t.require(t.digest(out / split / name) == expected, 'LETTER export artifact changed')
        manifest = t.read(out / split / 'manifest.json')
        t.require(manifest['schema'] == SCHEMA + '_ranking' and manifest['status'] == 'PASS' and
                  manifest['retriever_model'] == MODEL and manifest['split'] == split and
                  manifest['domain'] == author_manifest['domain'] and
                  manifest['n_questions'] == author_manifest['counts'][split] and
                  manifest['full_catalog'] is True and manifest['seen_filter'] is False and
                  manifest['gt_injection'] is False and manifest['k'] == 10 and
                  manifest['data_identity'] == config['data_identity'] and
                  manifest['selected_checkpoint'] == winner['best_checkpoint'] and
                  manifest['selection_sha256'] == marker['selection_sha256'] and
                  manifest['source_sha256'] == source_identity(Path(__file__).resolve().parents[2]),
                  'LETTER export source closure differs')
        for kind in ('queries', 'labels', 'catalog'):
            expected = data / ('catalog.json' if kind == 'catalog' else
                               f'queries_{split}.jsonl' if kind == 'queries' else f'{split}.jsonl')
            t.require(Path(manifest[kind + '_path']).resolve() == expected and
                      t.digest(expected) == manifest[kind + '_sha256'] ==
                      config['data_identity']['files_sha256'][expected.name],
                      'LETTER export author source changed: ' + kind)
        queries = list(t.json_rows(data / f'queries_{split}.jsonl'))
        rankings = list(t.json_rows(out / split / 'rankings.jsonl'))
        t.require(len(queries) == len(rankings) == manifest['n_questions'], 'Incomplete LETTER query export')
        t.require(len({row['sample_id'] for row in rankings}) == len(rankings), 'Duplicate LETTER query')
        for query, ranking in zip(queries, rankings):
            t.require(set(ranking) == {'sample_id', 'domain', 'user_id', 'split', 'candidate_item_ids',
                                      'candidate_scores', 'retriever_model'} and
                      all(query[key] == ranking[key] for key in ('sample_id', 'domain', 'user_id', 'split')) and
                      ranking['retriever_model'] == MODEL and
                      len(ranking['candidate_item_ids']) == len(set(ranking['candidate_item_ids'])) == 10 and
                      set(ranking['candidate_item_ids']) <= items and
                      len(ranking['candidate_scores']) == 10 and np.isfinite(ranking['candidate_scores']).all(),
                      'LETTER ranking query identity, item pool or scores differ')
    return selected
