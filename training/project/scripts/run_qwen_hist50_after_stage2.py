#!/usr/bin/env python3
"""Wait for the existing two-epoch campaign, then serve and evaluate two Qwens.

Never writes training controls. GPU locks are acquired only after the existing
training AND its scheduled final/best test have completed successfully.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import traceback
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / 'runs/decider2b_v8_lora_movielens32m_enriched_stage2_10k_gpu0_5_6_7_v1'
TEST = ROOT / 'runs/decider_movielens32m_stage2_final_best_test_v1'
OUT = ROOT / 'runs/qwen_hist50_ood_after_stage2_20260930'
INPUTS = ROOT / 'data/processed/hist50_qwen_generation_inputs_v1'
PYTHON = ROOT / '.venv-decider/bin/python'
SERVER_PYTHON = Path('/home/lyq/anaconda3/envs/easyr1/bin/python')
MODEL_KEYS = ('qwen25_7b_instruct', 'qwen3_8b_base')
DEVICES = (0, 5, 6, 7)
PORT = 18300
LOCK_HELD = False


def now():
    return datetime.now().astimezone().isoformat(timespec='seconds')


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def atomic(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + f'.tmp.{os.getpid()}')
    with tmp.open('w') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    tmp.replace(path)


def status(state, **kw):
    atomic(OUT / 'status.json', {'state': state, 'pid': os.getpid(), 'updated_at': now(), **kw})


def require(condition, message):
    if not condition:
        raise ValueError(message)


def prerequisite_status(train=TRAIN, test=TEST):
    """Read-only gate; a paused or merely idle GPU is never sufficient."""
    campaign = read(train / 'campaign_status.json') if (train / 'campaign_status.json').exists() else {}
    if campaign.get('state') == 'failed':
        raise RuntimeError('Original stage-two campaign failed: ' + str(campaign.get('error')))
    if not (train / 'FINISHED.json').exists():
        return False, {'reason': 'waiting_for_two_epochs', 'original_campaign': campaign}
    progress = read(train / 'FINISHED.json')['progress']
    require((progress.get('epoch'), progress.get('update'), progress.get('questions_seen')) == (2, 6250, 200000),
            'Finished training does not match the authorized two-epoch schedule')
    if not (test / 'COMPLETE').exists() or campaign.get('state') != 'complete':
        return False, {'reason': 'waiting_for_scheduled_final_best_test', 'progress': progress,
                       'original_campaign': campaign}
    marker = read(test / 'COMPLETE')
    require(marker.get('requested_roles') == ['final', 'best'], 'Original final/best test coverage differs')
    require(sha(test / 'metrics.json') == marker['metrics_sha256'], 'Original final/best metrics changed')
    config = read(test / 'config.json')
    require(config['finished_sha256'] == sha(train / 'FINISHED.json') and config['split'] == 'test'
            and config['n_questions_per_checkpoint'] == 10000, 'Original test is not bound to finished training')
    require(not (train / 'control.json').exists() and not (train / 'campaign_cancel.json').exists(),
            'An explicit training control/cancellation remains; do not automatically claim resources')
    return True, {'reason': 'original_campaign_complete', 'progress': progress,
                  'finished_sha256': sha(train / 'FINISHED.json'), 'test_complete_sha256': sha(test / 'COMPLETE'),
                  'test_metrics_sha256': marker['metrics_sha256'], 'original_campaign': campaign}


def check_stop():
    if (OUT / 'STOP').exists():
        raise InterruptedError('This Qwen campaign was explicitly stopped')


def verify_frozen(config, weights=None):
    for name, digest in config['files_sha256'].items():
        require(sha(name) == digest, 'Prepared campaign artifact changed: ' + name)
    if weights:
        inventory = read(OUT / 'model_inventory.json')['models'][weights]
        for name, digest in inventory['files_sha256'].items():
            require(sha(Path(inventory['path']) / name) == digest, 'Model file changed: ' + name)


def prepare():
    if (OUT / 'campaign.json').exists():
        config = read(OUT / 'campaign.json'); verify_frozen(config)
        return config
    require((INPUTS / 'COMPLETE').is_file(), 'Generation input export is not complete')
    manifest = read(INPUTS / 'manifest.json')
    require(manifest['status'] == 'PASS' and manifest['n_questions'] == 16495, 'Unexpected generation cohort')
    inventory = read(OUT / 'model_inventory.json')
    require(inventory['status'] == 'PASS' and set(inventory['models']) == set(MODEL_KEYS), 'Model inventory incomplete')
    runtime = read(OUT / 'runtime.json')
    require(runtime['status'] == 'PASS' and runtime['vllm'] == '0.11.0', 'Runtime probe not complete')
    preflight_path = ROOT / 'results/qwen_hist50_preflight.json'
    preflight = read(preflight_path)
    require(preflight['status'] == 'PASS', 'Independent preflight has not passed')
    for name, digest in preflight['code_sha256'].items():
        require(sha(name) == digest, 'Reviewed implementation changed: ' + name)
    source_files = [Path(__file__).resolve(), ROOT / 'scripts/evaluate_qwen_hist50_ood.py',
                    ROOT / 'scripts/export_hist50_qwen_inputs.py', ROOT / 'scripts/report_qwen_hist50_ood.py',
                    ROOT / 'scripts/plot_qwen_hist50_ood.py', ROOT / 'scripts/append_qwen_hist50_to_exp_res.py', preflight_path,
                    ROOT / 'scripts/run_decider_latest_rating_ood.py', OUT / 'model_inventory.json', OUT / 'runtime.json',
                    ROOT / 'results/decider_hist50_step6000_final_independent_audit.json',
                    TRAIN / 'run_config.json']
    source_files += [p for p in INPUTS.iterdir() if p.is_file()]
    config = {
        'created_at': now(), 'status': 'PREPARED', 'inputs': str(INPUTS), 'input_manifest_sha256': sha(INPUTS / 'manifest.json'),
        'n_questions': 16495, 'models': [dict(key=key, directory=str(OUT / key), model_path=inventory['models'][key]['path'])
                                        for key in MODEL_KEYS],
        'reference_audit': str(ROOT / 'results/decider_hist50_step6000_final_independent_audit.json'),
        'reference_audit_sha256': sha(ROOT / 'results/decider_hist50_step6000_final_independent_audit.json'),
        'training_run': str(TRAIN), 'scheduled_test': str(TEST), 'physical_devices': list(DEVICES),
        'tensor_parallel_size': 4, 'dtype': 'bfloat16', 'max_model_len': 16384, 'max_num_seqs': 64,
        'max_num_batched_tokens': 16384, 'gpu_memory_utilization': .88, 'host': '127.0.0.1', 'port': PORT,
        'server_python': str(SERVER_PYTHON), 'client_python': str(SERVER_PYTHON), 'report_python': str(PYTHON), 'concurrency': 32,
        'protocol': 'All samples: free analysis max512 -> constrained final rating max32; temperature0 seed42; no GT input',
        'gate': 'Training FINISHED(6250,2epochs,200000visits) AND original final/best test COMPLETE AND campaign complete AND free GPUs',
        'files_sha256': {str(p): sha(p) for p in source_files},
    }
    atomic(OUT / 'campaign.json', config)
    status('prepared', required_physical_devices=list(DEVICES), n_questions=16495)
    return config


def wait_resources(config, stack):
    from run_decider_latest_rating_ood import require_free_gpus
    while True:
        check_stop()
        ready, evidence = prerequisite_status()
        if ready:
            acquired = ExitStack()
            try:
                for name in ('kev_gpu0_7.lock', 'decider_gpu5_6.lock'):
                    f = acquired.enter_context((ROOT / 'logs/runs' / name).open('a'))
                    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                snapshot = require_free_gpus(DEVICES)
                ready_again, evidence = prerequisite_status()
                require(ready_again, 'Original campaign readiness changed')
            except (BlockingIOError, RuntimeError) as error:
                acquired.close()
                status('waiting_for_free_gpus', reason=str(error), prerequisite=evidence)
            except BaseException:
                acquired.close(); raise
            else:
                stack.enter_context(acquired)
                atomic(OUT / 'handover.json', {'checked_at': now(), 'prerequisite': evidence, 'gpus': snapshot})
                verify_frozen(config)
                return
        else:
            status('waiting_for_original_campaign', **evidence)
        time.sleep(30)


def server_command(config, model):
    return [str(SERVER_PYTHON), '-m', 'vllm.entrypoints.openai.api_server', '--model', model['model_path'],
            '--served-model-name', model['key'], '--host', '127.0.0.1', '--port', str(PORT),
            '--tensor-parallel-size', '4', '--distributed-executor-backend', 'mp', '--dtype', 'bfloat16',
            '--max-model-len', str(config['max_model_len']), '--max-num-seqs', str(config['max_num_seqs']),
            '--max-num-batched-tokens', str(config['max_num_batched_tokens']),
            '--gpu-memory-utilization', str(config['gpu_memory_utilization']), '--generation-config', 'vllm',
            '--seed', '42', '--enable-prefix-caching', '--structured-outputs-config', '{"backend":"xgrammar"}',
            '--disable-log-requests']


def terminate_owned(process):
    if process.poll() is not None:
        # Workers can briefly outlive their parent; this is our own session.
        try: os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError: pass
        return
    os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=45)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL); process.wait(timeout=15)


def server_environment():
    env = os.environ.copy()
    for key in ('PYTHONPATH', 'VLLM_API_KEY', 'PYTORCH_CUDA_ALLOC_CONF', 'PYTORCH_ALLOC_CONF'):
        env.pop(key, None)
    env.update(CUDA_VISIBLE_DEVICES='0,5,6,7', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1',
               TOKENIZERS_PARALLELISM='false', PYTHONUNBUFFERED='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
               VLLM_WORKER_MULTIPROC_METHOD='spawn', VLLM_NO_USAGE_STATS='1', DO_NOT_TRACK='1')
    return env


def wait_server(process, model):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.monotonic() + 1200
    while time.monotonic() < deadline:
        check_stop()
        require(process.poll() is None, f"vLLM server exited during startup ({process.returncode})")
        try:
            with opener.open(f'http://127.0.0.1:{PORT}/v1/models', timeout=5) as response:
                payload = json.load(response)
            require(any(m['id'] == model['key'] and m.get('root') == model['model_path'] for m in payload['data']),
                    'Unexpected model/path served by local endpoint')
            atomic(OUT / f"{model['key']}_server_ready.json", {'ready_at': now(), 'models_response': payload})
            return
        except (OSError, TimeoutError):
            time.sleep(5)
    raise TimeoutError('vLLM server did not become ready within 20 minutes')


def run_evaluator(config, model, server_process, pilot=False):
    destination = OUT / (model['key'] + '_pilot') if pilot else Path(model['directory'])
    command = [config['client_python'], str(ROOT / 'scripts/evaluate_qwen_hist50_ood.py'),
               '--input', str(INPUTS / (model['key'] + '_requests.jsonl')), '--manifest', str(INPUTS / 'manifest.json'),
               '--model', model['key'], '--model-key', model['key'], '--base-url', f'http://127.0.0.1:{PORT}/v1',
               '--out', str(destination), '--concurrency', str(6 if pilot else config['concurrency'])]
    if pilot: command.extend(['--pilot-per-domain', '2'])
    if (destination / 'run_config.json').exists(): command.append('--resume')
    env = server_environment(); env['CUDA_VISIBLE_DEVICES'] = ''; env['OMP_NUM_THREADS'] = '1'
    with (OUT / (model['key'] + ('_pilot' if pilot else '') + '_client.log')).open('ab', buffering=0) as log:
        child = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=log,
                                 stderr=subprocess.STDOUT, start_new_session=True)
        atomic(OUT / (model['key'] + ('_pilot' if pilot else '') + '_client_launch.json'),
               {'started_at': now(), 'pid': child.pid, 'argv': command})
        try:
            while child.poll() is None:
                check_stop()
                require(server_process.poll() is None, 'vLLM server exited during evaluation')
                status('pilot' if pilot else 'evaluating', model=model['key'], client_pid=child.pid,
                       model_output=str(destination))
                time.sleep(15)
            require(child.returncode == 0, f"Evaluator failed for {model['key']}; see client log")
            require((destination / 'COMPLETE').exists(), 'Evaluator exited without COMPLETE')
            if pilot:
                rows = [json.loads(line) for line in (destination / 'predictions.jsonl').open()]
                require(len(rows) == 6 and all(type(row.get('predicted_rating')) is int for row in rows),
                        'Pilot did not produce six valid ratings; stop before full evaluation')
        finally:
            terminate_owned(child)


def finalize_reports(config):
    """Idempotent CPU-only completion, also usable after inference has finished."""
    check_stop()
    marker = read(OUT / 'COMPLETE')
    require(marker['models'] == list(MODEL_KEYS) and marker['n_questions_per_model'] == 16495,
            'Unexpected completed campaign coverage')
    require(marker['report_sha256'] == sha(OUT / 'report.md')
            and marker['comparison_sha256'] == sha(OUT / 'comparison.json'), 'Completed report changed')
    audit = read(OUT / 'paired_audit.json')
    require(audit == read(OUT / 'comparison.json')['audit'] and audit['status'] == 'PASS'
            and audit['campaign_sha256'] == sha(OUT / 'campaign.json'), 'Completed audit changed')
    for model in config['models']:
        require(sha(Path(model['directory']) / 'COMPLETE') == audit['models'][model['key']]['complete_sha256'],
                'Completed model seal changed')
    status('finalizing_reports')
    env = server_environment(); env['CUDA_VISIBLE_DEVICES'] = ''; env['OMP_NUM_THREADS'] = '1'
    if audit['all_qwen_parses_valid']:
        proof_path = ROOT / 'results/qwen_hist50_ood_comparison_plots.json'
        if proof_path.exists():
            proof = read(proof_path)
            expected_sources = {str(OUT / name) for name in ('comparison.json', 'paired_audit.json', 'campaign.json', 'COMPLETE')}
            require(proof['status'] == 'PASS' and proof['all_qwen_parses_valid']
                    and set(proof['source_files_sha256']) == expected_sources
                    and proof['script_sha256'] == sha(ROOT / 'scripts/plot_qwen_hist50_ood.py'),
                    'Previously generated plot is not bound to this completed campaign')
            for name, digest in {**proof['source_files_sha256'], **proof['output_files_sha256']}.items():
                require(sha(name) == digest, 'Previously generated plot provenance changed: ' + name)
        else:
            subprocess.run([str(PYTHON), str(ROOT / 'scripts/plot_qwen_hist50_ood.py'), '--campaign', str(OUT)],
                           cwd=ROOT, env=env, check=True)
    subprocess.run([str(PYTHON), str(ROOT / 'scripts/append_qwen_hist50_to_exp_res.py'), '--campaign', str(OUT)],
                   cwd=ROOT, env=env, check=True)
    status('complete', n_questions_per_model=16495, report=str(OUT / 'report.md'), consolidated_report=str(ROOT / 'exp_res.md'))


def main():
    global LOCK_HELD
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    os.chdir(ROOT)
    with (OUT / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        LOCK_HELD = True
        config = prepare()
        if args.prepare_only:
            print(json.dumps({'status': 'PASS', 'campaign': str(OUT / 'campaign.json')})); return
        require(args.resume, 'Explicit --resume is required to start the prepared campaign')
        if (OUT / 'COMPLETE').exists():
            finalize_reports(config)
            return
        with ExitStack() as locks:
            wait_resources(config, locks)
            for model in config['models']:
                check_stop()
                require(prerequisite_status()[0], 'Original campaign readiness changed before next model')
                if (Path(model['directory']) / 'COMPLETE').exists():
                    continue  # The report independently verifies all seals before accepting it.
                verify_frozen(config, model['key'])
                with socket.socket() as sock:
                    sock.bind(('127.0.0.1', PORT))
                from run_decider_latest_rating_ood import require_free_gpus
                deadline = time.monotonic() + 120
                while True:
                    try: require_free_gpus(DEVICES); break
                    except RuntimeError:
                        if time.monotonic() > deadline: raise
                        time.sleep(5)
                command = server_command(config, model)
                status('starting_vllm', model=model['key'], argv=command)
                with (OUT / (model['key'] + '_server.log')).open('ab', buffering=0) as log:
                    process = subprocess.Popen(command, cwd=ROOT, env=server_environment(), stdin=subprocess.DEVNULL,
                                               stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                    atomic(OUT / (model['key'] + '_server_launch.json'), {'pid': process.pid, 'started_at': now(), 'argv': command})
                    try:
                        wait_server(process, model)
                        run_evaluator(config, model, process, pilot=True)
                        run_evaluator(config, model, process)
                    finally:
                        terminate_owned(process)
                        atomic(OUT / (model['key'] + '_server_stopped.json'), {'stopped_at': now(), 'returncode': process.poll()})
            status('reporting')
            env = server_environment(); env['CUDA_VISIBLE_DEVICES'] = ''; env['OMP_NUM_THREADS'] = '1'
            subprocess.run([str(PYTHON), str(ROOT / 'scripts/report_qwen_hist50_ood.py'), '--campaign', str(OUT)],
                           cwd=ROOT, env=env, check=True)
            require(read(OUT / 'paired_audit.json')['status'] == 'PASS', 'Final paired report audit failed')
            atomic(OUT / 'COMPLETE', {'completed_at': now(), 'models': list(MODEL_KEYS), 'n_questions_per_model': 16495,
                                    'report_sha256': sha(OUT / 'report.md'), 'comparison_sha256': sha(OUT / 'comparison.json')})
            finalize_reports(config)


if __name__ == '__main__':
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f'Controller received signal {signum}')
    signal.signal(signal.SIGTERM, interrupted)
    try:
        main()
    except BaseException as error:
        if not isinstance(error, SystemExit) and OUT.exists() and LOCK_HELD:
            status('stopped' if isinstance(error, (KeyboardInterrupt, InterruptedError)) else 'failed',
                   error=str(error), traceback=traceback.format_exc())
        raise
