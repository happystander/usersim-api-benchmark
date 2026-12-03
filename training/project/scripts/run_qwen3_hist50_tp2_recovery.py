#!/usr/bin/env python3
"""Resume only Qwen3 on GPUs 6,7 using an explicitly prepared TP2 campaign.

The frozen original controller supplies locks, original-training completion
gates, own-session cleanup, inference, and reporting. Importing this module
does not alter it or start work. This wrapper never prepares a default config.
"""
from __future__ import annotations

from contextlib import contextmanager
import signal
from pathlib import Path
import traceback

import run_qwen_hist50_after_stage2 as prior

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs/qwen_hist50_ood_tp2_recovery_20261001'
OLD_OUT = ROOT / 'runs/qwen_hist50_ood_after_stage2_20260930'
DEVICES = (6, 7)
PORT = 18302
WRAPPER = Path(__file__).resolve()
ORIGINAL_SERVER_COMMAND = prior.server_command
ORIGINAL_SERVER_ENVIRONMENT = prior.server_environment


def validate_config(config):
    """Refuse a TP4 config, changed protocol, or a writable old model output."""
    expected = {'physical_devices': list(DEVICES), 'tensor_parallel_size': 2,
                'port': PORT, 'host': '127.0.0.1', 'max_num_seqs': 32,
                'concurrency': 32, 'max_model_len': 16384}
    for key, value in expected.items():
        prior.require(config.get(key) == value, 'TP2 recovery configuration differs: ' + key)
    old = prior.read(OLD_OUT / 'campaign.json')
    fixed = ('inputs', 'input_manifest_sha256', 'n_questions', 'reference_audit',
             'reference_audit_sha256', 'training_run', 'scheduled_test', 'dtype',
             'max_model_len', 'max_num_batched_tokens', 'gpu_memory_utilization',
             'server_python', 'client_python', 'report_python', 'protocol', 'gate')
    for key in fixed:
        prior.require(config[key] == old[key], 'Frozen evaluation protocol changed: ' + key)
    expected_models = [dict(old['models'][0]), dict(old['models'][1])]
    for model in expected_models:
        model['directory'] = str(OUT / model['key'])
    prior.require(config['models'] == expected_models, 'Recovery model directories or identities changed')
    prior.require([m['key'] for m in config['models']] == list(prior.MODEL_KEYS), 'Model order changed')
    old_model = OLD_OUT / 'qwen25_7b_instruct'
    reused_model = OUT / 'qwen25_7b_instruct'
    prior.require(reused_model.resolve().parent == OUT.resolve()
                  and not reused_model.is_symlink(), 'Qwen25 archive must be local regular files')
    prior.require((OUT / 'qwen3_8b_base').resolve().parent == OUT.resolve(),
                  'Qwen3 output must stay inside the recovery directory')
    complete = prior.read(old_model / 'COMPLETE')
    prior.require(complete.get('status') == 'PASS' and complete.get('n_questions') == 16495,
                  'Qwen25 output is not complete; recovery must never rerun it')
    for name in ('COMPLETE', 'predictions.jsonl'):
        prior.require(not (reused_model / name).is_symlink()
                      and prior.sha(reused_model / name) == prior.sha(old_model / name),
                      'Qwen25 archive differs from its original sealed output: ' + name)
    provenance_path = reused_model / '_REUSED_RESULT.json'
    provenance = prior.read(provenance_path)
    prior.require(provenance['source_directory'] == str(old_model)
                  and provenance['source_complete_sha256'] == prior.sha(old_model / 'COMPLETE')
                  and provenance['source_predictions_sha256'] == complete['predictions_sha256'],
                  'Qwen25 reuse provenance differs')
    prior.require(prior.sha(reused_model / 'predictions.jsonl') == complete['predictions_sha256'],
                  'Qwen25 predictions differ from their COMPLETE seal')
    prior.require(config['reused_results']['qwen25_7b_instruct'] == {
        'directory': str(reused_model), 'provenance_file': str(provenance_path)},
        'Campaign does not bind the Qwen25 reuse provenance')
    frozen = config['files_sha256']
    for name, digest in old['files_sha256'].items():
        prior.require(frozen.get(name) == digest, 'Original frozen dependency removed or changed: ' + name)
    for path in (WRAPPER, OLD_OUT / 'campaign.json', old_model / 'COMPLETE',
                 reused_model / 'COMPLETE', provenance_path,
                 OUT / 'model_inventory.json', OUT / 'runtime.json'):
        prior.require(frozen.get(str(path)) == prior.sha(path), 'Recovery source is not frozen: ' + str(path))


def prepare_existing():
    path = OUT / 'campaign.json'
    prior.require(path.is_file(), 'Root must prebuild the TP2 campaign.json; automatic preparation is disabled')
    config = prior.read(path)
    validate_config(config)
    prior.verify_frozen(config)
    return config


def server_environment():
    env = ORIGINAL_SERVER_ENVIRONMENT()
    env['CUDA_VISIBLE_DEVICES'] = '6,7'
    return env


def server_command(config, model):
    prior.require(config.get('physical_devices') == list(DEVICES)
                  and config.get('tensor_parallel_size') == 2 and config.get('port') == PORT,
                  'Server launch requires the explicit TP2 configuration')
    prior.require(model['key'] == 'qwen3_8b_base'
                  and Path(model['directory']).resolve() == (OUT / 'qwen3_8b_base').resolve(),
                  'Recovery may only launch Qwen3 into its new output directory')
    command = ORIGINAL_SERVER_COMMAND(config, model)
    tp_position = command.index('--tensor-parallel-size') + 1
    prior.require(command[tp_position] == '4', 'Original server command contract changed')
    command[tp_position] = '2'
    prior.require(command[command.index('--port') + 1] == str(PORT), 'Recovery port override was not applied')
    return command


@contextmanager
def configured_prior():
    """Change only this process's imported module; restore it on every exit."""
    overrides = dict(OUT=OUT, DEVICES=DEVICES, PORT=PORT, LOCK_HELD=False,
                     prepare=prepare_existing, server_environment=server_environment,
                     server_command=server_command)
    saved = {name: getattr(prior, name) for name in overrides}
    try:
        for name, value in overrides.items():
            setattr(prior, name, value)
        yield
    finally:
        for name, value in saved.items():
            setattr(prior, name, value)


def interrupted(signum, frame):
    # Raising unwinds the original controller's own-child/session finally blocks.
    raise KeyboardInterrupt(f'TP2 recovery controller received signal {signum}')


def main():
    prior.require((OUT / 'campaign.json').is_file(),
                  'Root must prebuild the TP2 campaign.json; automatic preparation is disabled')
    old_handler = signal.signal(signal.SIGTERM, interrupted)
    try:
        with configured_prior():
            try:
                prior.main()
            except BaseException as error:
                # A duplicate controller must not overwrite the live owner's status.
                if not isinstance(error, SystemExit) and prior.LOCK_HELD:
                    prior.status('stopped' if isinstance(error, (KeyboardInterrupt, InterruptedError)) else 'failed',
                                 error=str(error), traceback=traceback.format_exc())
                raise
    finally:
        signal.signal(signal.SIGTERM, old_handler)


if __name__ == '__main__':
    main()
