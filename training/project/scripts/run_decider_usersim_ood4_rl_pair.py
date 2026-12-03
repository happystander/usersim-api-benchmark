#!/usr/bin/env python3
"""Evaluate the completed joint SFT/RL endpoints on the same frozen four-domain suite."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess

from usersim_ood4_common import ROOT, PROTOCOL, UserSimCache, common, require

TRAIN = ROOT / 'runs/decider_joint_sft210k_then_rl50k_20261007'
OUT = ROOT / 'runs/decider_usersim_ood4_sft2_vs_rl2_20261011'
OLD = ROOT / 'runs/decider_usersim_ood4_sft_epoch1_20261009'
CACHE = ROOT / 'data/processed/decider_usersim_ood4_20261009/native/combined'
CACHE_SHA = '1f92b3186a391e36edc56918a12a606e761136fb0140b0404037e9fe07e9a88a'
PYTHON = ROOT / '.venv-decider/bin/python'
DEVICES = (0, 3, 6, 7)
MODELS = [('sft_epoch2_step8750', TRAIN / 'sft/checkpoints/step_00008750'),
          ('rl_epoch2_step2084', TRAIN / 'rl/checkpoints/step_00002084')]
LOCKS = [ROOT / 'logs/runs/kev_gpu0_7.lock', ROOT / 'logs/runs/decider_gpu5_6.lock']


def now():
    return datetime.now().astimezone().isoformat(timespec='seconds')


def read(path):
    return json.loads(Path(path).read_text())


def validate_pair(sft, rl, rl_config):
    for identity, step in [(sft, 8750), (rl, 2084)]:
        p = identity['progress']
        require(p['update'] == step and p['epoch'] == 2 and p.get('epoch_endpoint') is True,
                'Wrong two-epoch endpoint in RL comparison')
    for key in ('init_adapter', 'reference_adapter'):
        require(Path(rl_config[key]).resolve() == Path(sft['path']).resolve()
                and rl_config[key + '_identity'] == sft['files_sha256'],
                'RL initialization/reference is not this exact SFT endpoint')


def environment():
    return dict(os.environ, CUDA_VISIBLE_DEVICES='0,3,6,7', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2',
                OPENBLAS_NUM_THREADS='2', TOKENIZERS_PARALLELISM='false', PYTHONUNBUFFERED='1',
                HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',
                PYTHONPATH=str(ROOT / 'src') + ':' + str(ROOT / 'vendor/decider'))


def status(out, state, **extra):
    common.atomic_json(out / 'status.json', {'state': state, 'time': now(), 'pid': os.getpid(), **extra})


def validate_out(out):
    out = Path(out).resolve()
    require(ROOT in out.parents and out.parent == ROOT / 'runs', 'Output must be a separate project run')
    require(out not in (TRAIN, OLD) and not any(out == p for _, p in MODELS), 'Protected output overlap')
    return out


def preflight(out):
    out = validate_out(out)
    out.mkdir(parents=True, exist_ok=True)
    require(read(TRAIN / 'COMPLETE')['status'] == 'PASS', 'Training campaign must already be complete')
    cache = UserSimCache(CACHE)
    require(cache.manifest_sha256 == CACHE_SHA and len(cache) == 15200, 'Changed four-domain cohort')
    audit = read(OLD / 'dataset_audit.json')
    require(audit['status'] == 'PASS' and audit['cache_manifest_sha256'] == CACHE_SHA
            and audit['n_questions'] == len(cache), 'Missing matching full source/native-input audit')
    for name, expected in audit['evidence_sha256'].items():
        require(common.digest(name) == expected, 'Source audit evidence changed: ' + name)
    from evaluate_decider_joint_epoch_ood import checkpoint_proof
    base, identities, headers = None, {}, {}
    for label, path in MODELS:
        model, identity = common.model_identity(ROOT / 'data/models/decider_2b_v8', path,
                                                ROOT / 'configs/decider_model_lock.json')
        require(base is None or model == base, 'Model bases differ')
        base = model
        identities[label] = identity
        headers[label] = checkpoint_proof(identity, base['path'])
        phase = 'sft' if label.startswith('sft') else 'rl'
        finished = read(TRAIN / phase / 'FINISHED.json')
        require(finished['progress'] == identity['progress'] and Path(finished['checkpoint']).resolve() == path,
                'Checkpoint is not the completed training endpoint')
    validate_pair(identities[MODELS[0][0]], identities[MODELS[1][0]], read(MODELS[1][1] / 'run_config.json'))
    require(headers[MODELS[0][0]] == headers[MODELS[1][0]] and headers[MODELS[0][0]]['n_tensors'] == 372,
            'SFT/RL LoRA tensor structures differ')
    sources = [Path(__file__), ROOT / 'scripts/report_decider_usersim_ood4_rl_pair.py',
               ROOT / 'scripts/evaluate_decider_usersim_ood.py', ROOT / 'scripts/usersim_ood4_common.py',
               ROOT / 'scripts/evaluate_decider_benchmarks.py', ROOT / 'scripts/evaluate_decider_joint_epoch_ood.py',
               ROOT / 'scripts/audit_report_decider_usersim_ood.py', ROOT / 'scripts/append_mixed_experiment_report.py',
               ROOT / 'scripts/run_decider_latest_rating_ood.py', ROOT / 'src/decider_usersim/runtime.py',
               ROOT / 'vendor/decider/decider/model.py', ROOT / 'vendor/decider/decider/prompt.py']
    evidence = {str(p): common.digest(p) for p in [OLD / 'dataset_audit.json', OLD / 'comparison.json',
                OLD / 'COMPLETE', TRAIN / 'COMPLETE', TRAIN / 'campaign_plan.json',
                TRAIN / 'sft/FINISHED.json', TRAIN / 'rl/FINISHED.json']}
    evidence.update(audit['evidence_sha256'])
    import importlib.metadata
    proof = {'status': 'PASS', 'base': base, 'models': identities, 'adapter_headers': headers,
             'cache_manifest_sha256': CACHE_SHA, 'n_questions': len(cache), 'cache': str(CACHE),
             'protocol': PROTOCOL, 'physical_devices': list(DEVICES), 'world_size': 4,
             'source_sha256': {str(p): common.digest(p) for p in sources}, 'evidence_sha256': evidence,
             'packages': {name: importlib.metadata.version(name) for name in ('torch', 'transformers', 'peft')},
             'contrast': 'rl_epoch2_step2084 minus sft_epoch2_step8750',
             'training_already_complete': True, 'start_or_resume_training': False,
             'micro_max_rows': 12, 'micro_max_tokens': 100000}
    destination = out / 'preflight.json'
    if destination.exists():
        require(read(destination) == proof, 'Previously frozen preflight changed')
    else:
        common.atomic_json(destination, proof)
    return proof


def evaluate(out, label, adapter):
    target = out / label
    command = [str(PYTHON), '-m', 'torch.distributed.run', '--standalone', '--nproc_per_node=4',
               str(ROOT / 'scripts/evaluate_decider_usersim_ood.py'), '--cache', str(CACHE),
               '--out', str(target), '--adapter', str(adapter)]
    if (target / 'run_config.json').exists():
        command.append('--resume')
    status(out, 'evaluating', model=label)
    with (out / (label + '.log')).open('a', buffering=1) as log:
        child = subprocess.Popen(command, cwd=ROOT, env=environment(), stdin=subprocess.DEVNULL,
                                 stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            common.atomic_json(out / (label + '_launch.json'), {'pid': child.pid, 'command': command, 'time': now()})
            code = child.wait()
        except BaseException:
            if child.poll() is None:
                try:
                    os.killpg(child.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    child.wait(timeout=45)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(child.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    child.wait()
            raise
    require(code == 0 and (target / 'COMPLETE').exists(), f'{label} evaluation failed: {code}')


def run(out):
    out = validate_out(out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        proof = preflight(out)
        if (out / 'COMPLETE').exists():
            marker = read(out / 'COMPLETE')
            require(marker['status'] == 'PASS', 'Invalid completion')
            for path, expected in marker['evidence_sha256'].items():
                require(common.digest(path) == expected, 'Completed campaign evidence changed')
            return
        try:
            status(out, 'preflight_passed')
            with ExitStack() as stack:
                for path in LOCKS:
                    gpu_lock = stack.enter_context(path.open('a'))
                    fcntl.flock(gpu_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                from run_decider_latest_rating_ood import require_free_gpus
                common.atomic_json(out / 'gpu_before_evaluation.json', require_free_gpus(DEVICES))
                for label, adapter in MODELS:
                    for category in ('source_sha256', 'evidence_sha256'):
                        for path, expected in proof[category].items():
                            require(common.digest(path) == expected, 'Frozen evaluation evidence changed: ' + path)
                    for name, expected in proof['base']['files_sha256'].items():
                        require(common.digest(Path(proof['base']['path']) / name) == expected, 'Base weights changed')
                    for name, expected in proof['models'][label]['files_sha256'].items():
                        require(common.digest(adapter / name) == expected, 'Adapter checkpoint changed')
                    evaluate(out, label, adapter)
                status(out, 'auditing_and_reporting')
                with (out / 'report.log').open('a', buffering=1) as log:
                    subprocess.run([str(PYTHON), str(ROOT / 'scripts/report_decider_usersim_ood4_rl_pair.py'),
                                    '--out', str(out)], cwd=ROOT, env=environment(), stdout=log,
                                   stderr=subprocess.STDOUT, check=True)
            require(read(out / 'REPORT_COMPLETE')['status'] == 'PASS', 'Report audit is incomplete')
            from append_mixed_experiment_report import append_immutable_report
            evidence = {str(out / name): common.digest(out / name)
                        for name in ('preflight.json', 'comparison.json', 'REPORT_COMPLETE', 'report.md')}
            append = append_immutable_report(out / 'report.md', 'decider-usersim-four-datasets-sft2-rl2-20261011',
                       '长历史四域：联合 SFT 第2轮与 RL 第2轮配对测评', evidence, out / 'append')
            common.atomic_json(out / 'append_result.json', append)
            evidence[str(out / 'append_result.json')] = common.digest(out / 'append_result.json')
            common.atomic_json(out / 'COMPLETE', {'status': 'PASS', 'finished_at': now(),
                               'n_questions_per_model': 15200, 'evidence_sha256': evidence})
            status(out, 'complete', models=[label for label, _ in MODELS], training_already_complete=True)
        except BaseException as exc:
            status(out, 'failed', error=repr(exc))
            raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--preflight-only', action='store_true')
    args = parser.parse_args(argv)
    if args.preflight_only:
        print(json.dumps({'status': preflight(args.out)['status'], 'out': str(args.out)}))
    else:
        run(args.out)


if __name__ == '__main__':
    def interrupted(*_):
        raise KeyboardInterrupt('Reap only this evaluation campaign and release its GPU locks')
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    main()
