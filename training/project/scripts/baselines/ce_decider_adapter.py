#!/usr/bin/env python3
"""Evaluate exact matched CE+same-KL epoch endpoints on GT-free native caches.

The frozen native engine is loaded privately. Its inference, batch packing,
finite T=1 probabilities, resumable journals and seal verification are retained.
Only checkpoint identity and prediction provenance change to the CE control.
No old evaluator or checkpoint is relabelled as this new training objective.
"""
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
BASE = Path('/data3/lyq/usersim_baselines_20261022')
sys.path[:0] = [str(ROOT/'scripts'), str(ROOT/'src'), str(ROOT/'vendor/decider')]
import train_sidreasoner_joint_ce_control as trainer
import evaluate_decider_benchmarks as common

SCHEMA = 'matched_ce_same_kl_native_input_only_evaluation_v1'
NATIVE_SHA = '566ab4010198406a1580f2540dd10db8ece0e2dbcf7a88fa323361cd72d60892'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def source_identity():
    paths = set(trainer.source_identity())
    paths.update(('scripts/baselines/ce_decider_adapter.py',
                  'scripts/baselines/native_decider_adapter.py'))
    return {p: common.digest(ROOT/p) for p in sorted(paths)}


def private_engine():
    path = Path(__file__).with_name('native_decider_adapter.py')
    require(common.digest(path) == NATIVE_SHA, 'Frozen native engine changed')
    spec = importlib.util.spec_from_file_location('_matched_ce_private_native_engine', path)
    engine = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(engine)
    return engine


def validate_lora_file(directory):
    from safetensors import safe_open
    directory = Path(directory).resolve()
    config = trainer.read(directory/'adapter_config.json')
    require(config.get('peft_type') == 'LORA' and config.get('r') == 16 and
            config.get('lora_alpha') == 32 and config.get('bias') == 'none' and
            not config.get('modules_to_save'), 'Expected complete r16/alpha32 LoRA-only adapter')
    with safe_open(directory/'adapter_model.safetensors', framework='pt', device='cpu') as handle:
        names = list(handle.keys())
        require(len(names) == 372 and all('.lora_A.' in n or '.lora_B.' in n for n in names),
                'Need all372 LoRA-only tensors')
        a_pairs = {n.replace('.lora_A.', '.lora_B.') for n in names if '.lora_A.' in n}
        b_pairs = {n for n in names if '.lora_B.' in n}
        require(a_pairs == b_pairs and len(a_pairs) == 186, 'Incomplete LoRA A/B pairs')
        for name in names:
            shape = handle.get_slice(name).get_shape()
            require(len(shape) == 2 and shape[0 if '.lora_A.' in name else 1] == 16,
                    'LoRA tensor rank differs')
    return config


def checked_identity(adapter, epoch, model_lock):
    """Read only training provenance before the compiler's broad cache guard.

    verify_ce_adapter checks the complete new CE schema, exact matched training
    data/reference/optimizer/curriculum, all checkpoint files, and the requested
    production epoch endpoint. No heldout records or GT sidecars are consumed.
    The subsequent forward reads only this frozen adapter and released model.
    """
    require(type(epoch) is int and 1 <= epoch <= 4, 'Need one exact epoch1..4 endpoint')
    proof = trainer.verify_ce_adapter(adapter, epoch=epoch, require_production=True)
    require(proof['status'] == 'PASS', 'CE checkpoint is not verified')
    cfg, progress = proof['config'], proof['progress']
    require(progress['epoch'] == epoch and progress['epoch_endpoint'] is True,
            'CE endpoint differs from request')
    base, _ = common.model_identity(cfg['model'], None, model_lock)
    require(cfg['model_lock_sha256'] == base['model_lock_sha256'] and
            all(base['files_sha256'].get(k) == v for k, v in cfg['base_files_sha256'].items()),
            'CE adapter and measured released base differ')
    adapter_config = validate_lora_file(proof['path'])
    identity = {'path': proof['path'], 'files_sha256': dict(proof['files_sha256']),
                'config': adapter_config, 'n_lora_tensors': 372,
                'progress': progress, 'checkpoint_schema': trainer.CHECKPOINT_SCHEMA,
                'checkpoint_complete_sha256': proof['checkpoint_sha256'],
                'control_protocol_sha256': cfg['control_protocol_sha256'],
                'production_result_eligible': True}
    # The engine consumes this five-file-style identity; retain every original
    # training-state hash as well, including the COMPLETE marker itself.
    identity['files_sha256']['COMPLETE'] = proof['checkpoint_sha256']
    require(identity['files_sha256']['adapter_model.safetensors'] == proof['adapter_sha256'],
            'CE proof and adapter weights differ')
    evidence = {'control_protocol': cfg['protocol'],
                'control_protocol_sha256': cfg['control_protocol_sha256'],
                'checkpoint_complete_sha256': proof['checkpoint_sha256'],
                'matched_rl_config_sha256': cfg['matched_rl_config_sha256'],
                'exact_epoch': epoch, 'extra_kl': .001,
                'objective': cfg['objective'], 'heldout_labels_read': False}
    return Path(cfg['model']).resolve(), Path(proof['path']).resolve(), base, identity, evidence


def configure_engine(engine, args, checked):
    model_path, adapter_path, measured_base, identity, evidence = checked
    policy = f'matched_ce_same_kl_epoch{args.epoch}'

    def resolve_policy(requested, _reference_root):
        require(requested == policy, 'Unregistered CE policy name')
        return model_path, adapter_path, evidence

    def adapter_identity(path, requested, base):
        require(requested == policy and Path(path).resolve() == adapter_path and base == measured_base,
                'CE inference changed measured model identity')
        # Adapter is already fully verified. These exact files are read again
        # before loading to detect any checkpoint mutation after verification.
        for filename, want in identity['files_sha256'].items():
            p = (adapter_path/filename).resolve()
            require(p.is_relative_to(adapter_path) and common.digest(p) == want,
                    'CE checkpoint changed after proof: '+filename)
        return identity

    original_record = engine.logits_to_record

    def ce_record(meta, logits, config_sha, model):
        row = original_record(meta, logits, config_sha, model)
        row['exposure_audit']['selection'] = f'fixed matched CE+sameKL completed epoch{args.epoch}; no heldout selection'
        row['exposure_audit']['training_objective'] = 'hard CE plus0.001 KL(policy||frozenSFT4375)'
        row['record_sha256'] = engine.digest({k: v for k, v in row.items() if k != 'record_sha256'})
        return row

    engine.SCHEMA = SCHEMA
    engine.resolve_policy = resolve_policy
    engine.adapter_identity = adapter_identity
    engine.source_identity = source_identity
    engine.logits_to_record = ce_record
    args.policy = policy
    args.reference_root = str(BASE/'runs/reference_models')  # Not read by replacement resolver.
    return engine


def infer(args):
    require(Path(args.out).resolve().is_relative_to(BASE), 'New CE evaluation output must be on data3')
    engine = private_engine()
    # Default GT and public test roots are denied before even checking training
    # provenance; the broad compiler-only historical-cache guard is installed
    # later by CompiledShard. Verification itself consumes no heldout records.
    engine.install_gt_guard(args.forbidden_path)
    checked = checked_identity(args.adapter, args.epoch, args.model_lock)
    engine = configure_engine(engine, args, checked)
    engine.infer(args)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--compiled', required=True)
    p.add_argument('--shard-index', type=int, required=True)
    p.add_argument('--adapter', required=True)
    p.add_argument('--epoch', type=int, required=True, choices=range(1, 5))
    p.add_argument('--model-lock', default=str(ROOT/'configs/decider_model_lock.json'))
    p.add_argument('--out', required=True)
    p.add_argument('--batch-rows', type=int, default=2)
    p.add_argument('--batch-tokens', type=int, default=32768)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--allow-smoke', action='store_true', help='Only permits a nonproduction input cache; checkpoint must still be a production epoch endpoint')
    p.add_argument('--forbidden-path', action='append', default=[])
    a = p.parse_args(argv)
    require(a.shard_index >= 0 and a.batch_rows > 0 and a.batch_tokens >= 64, 'Invalid inference dimensions')
    infer(a)


if __name__ == '__main__':
    main()
