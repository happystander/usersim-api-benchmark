#!/usr/bin/env python3
"""CE inference with the frozen native V3 exact-config metadata guard.

The checked CE checkpoint, native forward, T=1 probabilities and input arrays
are unchanged. Only the private engine and its explicit guard provenance are
versioned; no legacy model directory or test sidecar is ever allowed.
"""
from __future__ import annotations
import argparse
import importlib.util
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
BASE = Path('/data3/lyq/usersim_baselines_20261022')
sys.path[:0] = [str(ROOT / 'scripts/baselines'), str(ROOT / 'scripts'), str(ROOT / 'src')]
import ce_decider_adapter as original

trainer = original.trainer
common = original.common
require = original.require
checked_identity = original.checked_identity
validate_lora_file = original.validate_lora_file
SCHEMA = 'matched_ce_same_kl_native_input_only_evaluation_v2_exact_config_guard'
NATIVE_SHA = 'ba2a56ae1478f2f27287ccf1524d59fcfd1fc15dedfd5571b75cad6ff084ce09'
ORIGINAL_SHA = 'e0b04b007950301ac4f6dcc73c3ff3dd45e78003c5b43f3f22a0094d2c939cac'
EXTRA_SOURCES = ('scripts/baselines/ce_decider_adapter_v2.py',
    'scripts/baselines/native_decider_adapter_v2.py', 'scripts/baselines/native_decider_adapter_v3.py')


def source_identity():
    require(common.digest(original.__file__) == ORIGINAL_SHA, 'Frozen CE identity/checkpoint verifier changed')
    return {**original.source_identity(), **{p: common.digest(ROOT / p) for p in EXTRA_SOURCES}}


def private_engine():
    path = Path(__file__).with_name('native_decider_adapter_v3.py')
    require(common.digest(path) == NATIVE_SHA, 'Frozen exact-config native engine changed')
    spec = importlib.util.spec_from_file_location('_matched_ce_v2_exact_guard_engine', path)
    engine = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(engine)
    return engine


def guard_identity(checked):
    """An exact payload map derived exclusively from the measured CE proof."""
    _model, _adapter, base, adapter, _evidence = checked
    engine = private_engine()
    alias = engine.legacy_base_config_alias(base, adapter)
    allowed = {}
    for identity in (base, adapter):
        directory = Path(identity['path']).resolve()
        for filename, expected in identity['files_sha256'].items():
            path = (directory / filename).resolve()
            require(path.is_relative_to(directory) and path.is_file(), 'Measured CE payload path escapes')
            # Full payloads are already hashed by checked_identity. Recheck the
            # metadata here; the frozen native loader rechecks all weights.
            if filename in ('config.json', 'adapter_config.json', 'COMPLETE'):
                require(common.digest(path) == expected, 'Measured CE metadata changed')
            require(path.name not in ('labels.jsonl', 'golds.bin') and
                    not ('gold' in path.name and path.name.endswith('.npy')), 'GT cannot be approved')
            allowed[str(path)] = expected
    allowed[alias['legacy_base_config']] = alias['config_sha256']
    require(str(Path(alias['legacy_base_config']).parent) not in allowed,
            'A legacy model directory may never be approved')
    return alias, allowed


def verify_guard_config(config, checked):
    alias, allowed = guard_identity(checked)
    policy = f"matched_ce_same_kl_epoch{checked[4]['exact_epoch']}"
    require(config['schema'] == SCHEMA and
            config['source_sha256'] == source_identity() and
            config['peft_legacy_base_config_aliases'] == {policy: alias} and
            config['guard_approved_exact_files_sha256'] == allowed,
            'CE exact guard/schema/source provenance differs from the measured proof')
    return alias, allowed


def configure_engine(engine, args, checked):
    engine = original.configure_engine(engine, args, checked)
    alias, allowed = guard_identity(checked)
    engine.SCHEMA = SCHEMA
    engine.source_identity = source_identity
    # These values are copied into the immutable V3-engine run config. The
    # original approved_model_files() references unrelated old policies, so it
    # is deliberately replaced with only this measured CE endpoint's payloads.
    engine.approved_model_files = lambda: dict(allowed)
    engine._LEGACY_ALIAS_PROOFS = {args.policy: alias}
    return engine


def infer(args):
    require(Path(args.out).resolve().is_relative_to(BASE), 'CE output must remain on data3')
    engine = private_engine()
    # Deny real GT before provenance verification. The compiler's historical
    # whole-cache roots and explicit extra roots apply after train provenance
    # is verified, exactly as before; no test record is used for that proof.
    engine.approved_model_files = lambda: {}
    engine.install_gt_guard(())
    checked = checked_identity(args.adapter, args.epoch, args.model_lock)
    engine = configure_engine(engine, args, checked)
    engine.infer(args)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compiled', required=True)
    parser.add_argument('--shard-index', type=int, required=True)
    parser.add_argument('--adapter', required=True)
    parser.add_argument('--epoch', type=int, required=True, choices=range(1, 5))
    parser.add_argument('--model-lock', default=str(ROOT / 'configs/decider_model_lock.json'))
    parser.add_argument('--out', required=True)
    parser.add_argument('--batch-rows', type=int, default=2)
    parser.add_argument('--batch-tokens', type=int, default=32768)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--allow-smoke', action='store_true')
    parser.add_argument('--forbidden-path', action='append', default=[])
    args = parser.parse_args(argv)
    require(args.shard_index >= 0 and args.batch_rows > 0 and args.batch_tokens >= 64,
            'Invalid native CE inference dimensions')
    infer(args)


if __name__ == '__main__':
    main()
