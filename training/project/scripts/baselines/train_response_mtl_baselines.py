#!/usr/bin/env python3
"""Train source-domain MMoE/PLE categorical-response adaptations.

Training accepts only train and validation directories, each containing aligned
inputs.jsonl and labels.jsonl. Predict opens only input JSONL, never its labels.
All parameters, vocabularies, input/source hashes and validation selection are
saved. These are documented categorical architecture adaptations, not original paper benchmarks.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'src')]
import numpy as np
import torch
from torch.nn import functional as F
from decider_usersim.response_baselines import (collate_response, digest_object, fit_preprocessor, visible_features)
from decider_usersim.response_mtl_baselines import ARCHITECTURES, SourceMTLResponseModel as SourceResponseModel

SCHEMA = 'source_multitask_categorical_response_training_v1'
REFERENCE = Path('/data3/lyq/usersim_baselines_20261022/third_party/deepctr_torch_mtl_9eccef78e581')
SOURCES = ('scripts/baselines/train_response_mtl_baselines.py', 'src/decider_usersim/response_mtl_baselines.py',
    'src/decider_usersim/response_baselines.py', 'scripts/baselines/train_response_baselines.py',
    *[str(REFERENCE/p) for p in ('provenance.json','deepctr_torch/models/multitask/mmoe.py',
        'deepctr_torch/models/multitask/ple.py','deepctr_torch/layers/core.py',
        'deepctr_torch/layers/activation.py','LICENSE')])
DEFAULT_FORBIDDEN = (
    '/data3/lyq/usersim_baselines_20261022/runs/data/test',
    '/data3/lyq/usersim_baselines_20261022/runs/data/source_test',
    '/data3/lyq/usersim_baselines_20261022/runs/data/source_test_main30000',
    str(ROOT/'data/processed/decider_usersim_ood4_20261009'),
    str(ROOT/'data/processed/decider_rating_ood_hist50_capped10k_8k_v1'),
    str(ROOT/'data/processed/decider_rating_ood_hist50_capped10k_v1'))
UPSTREAM = {name: {'repo':'https://github.com/shenweichen/DeepCTR-Torch',
    'commit':'9eccef78e5810c61d6a04ddc7d96279e3db9c970','license':'Apache-2.0',
    'reference_status':'official library repository; not paper-author official code',
    'faithful_core':('shared experts and independent per-task softmax gates' if name=='mmoe' else
        'two progressive task-specific/shared extraction levels with task gates and shared gates'),
    'adaptations':['same frozen DIN/KuaiSim visible feature extraction and train-only vocabularies',
        'masked mean pooling of history item/metadata/past-feedback vectors',
        'categorical CE heads: 8 binary + 2 six-class KuaiSAR tasks, one ten-class MovieLens task',
        'one observed task label per row; no unobserved response imputation',
        'MovieLens is explicitly the single-task gated-expert limit, not evidence of multi-task transfer',
        'expert widths64/32, towers32, MMoE8 experts or PLE2specific+2shared at each of2levels',
        'same maximum3epochs, patience2, seed/LR/weight decay/feature budget as frozen response controls']}
    for name in ARCHITECTURES}


def now(): return datetime.now().astimezone().isoformat(timespec='seconds')
def require(ok, message):
    if not ok: raise ValueError(message)
def read(path): return json.loads(Path(path).read_text())
def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(4*1024*1024), b''): h.update(block)
    return h.hexdigest()
def atomic(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp.' + str(os.getpid()))
    temp.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + '\n')
    os.replace(temp, path)
def source_identity(): return {name: sha(ROOT/name) for name in SOURCES}


def install_open_guard(paths):
    """Deny Python-level open/os.open of any forbidden file or descendant.

    The audit hook is deliberately irreversible within this training process.
    It checks both symlink-resolved files and directories before any file read;
    merely mentioning a forbidden path in a provenance manifest is allowed.
    """
    blocked = tuple(sorted({str(Path(p).resolve()) for p in paths}))
    def guard(event, args):
        if event != 'open' or not args or not isinstance(args[0], (str, bytes, os.PathLike)): return
        candidate = str(Path(os.fsdecode(args[0])).resolve())
        if any(candidate == path or candidate.startswith(path+os.sep) for path in blocked):
            raise PermissionError('Response baseline file isolation forbids access: '+candidate)
    sys.addaudithook(guard)
    return list(blocked)


def training_forbidden_paths(args):
    paths = list(DEFAULT_FORBIDDEN) + list(args.forbidden_path)
    # Only the public manifest is read, never the test sidecars it describes.
    manifest = Path(args.train).resolve().parent/'manifest.json'
    if manifest.exists():
        declared = read(manifest).get('test_forbidden_paths', [])
        paths.extend(declared.keys() if isinstance(declared, dict) else declared)
    return install_open_guard(paths)


def event_key(row):
    uid = row['row_uid']
    pattern = r'/([0-9]+)(?:/question/|$)' if row['domain'] == 'kuaisar' else r'movielens32m:([0-9]+)'
    match = re.search(pattern, uid)
    return row['domain'] + ':' + (match.group(1) if match else uid.rsplit('/question/', 1)[0].removesuffix('/rating'))


def load_split(directory, domain, *, limit=0):
    directory = Path(directory).resolve()
    rows, labels, seen, events = [], [], set(), set()
    from itertools import zip_longest
    with (directory/'inputs.jsonl').open() as inputs, (directory/'labels.jsonl').open() as golds:
        for a, b in zip_longest(inputs, golds):
            require(a is not None and b is not None, 'Input/label cardinality differs')
            row, label = json.loads(a), json.loads(b)
            require(row['row_uid'] == label['row_uid'], 'Input/label UID mismatch')
            require(row['row_uid'] not in seen, 'Duplicate UID in input split')
            seen.add(row['row_uid'])
            if row['domain'] != domain: continue
            require(int(label['n_options']) == len(row['options']) and
                    0 <= int(label['label_index']) < len(row['options']), 'Invalid response target')
            require(not any(k in row for k in ('label','label_index','gold','ground_truth','_provenance')),
                    'Inference input contains a label field')
            if not limit or len(rows) < limit:
                visible_features(row)
                rows.append(row); labels.append(label)
                prov = label.get('_provenance', {})
                event = prov.get('event_key', prov.get('event_identity', event_key(row)))
                require(str(event) == event_key(row),
                        'Canonical source event identity differs from label provenance')
                events.add(str(event))
    require(rows, 'No rows for requested source domain')
    return rows, labels, {'directory': str(directory), 'inputs_sha256': sha(directory/'inputs.jsonl'),
        'labels_sha256': sha(directory/'labels.jsonl'), 'n_selected': len(rows),
        'uids_sha256': digest_object([r['row_uid'] for r in rows]), 'events': sorted(events)}


def device_batch(batch, device):
    return {k: v.to(device) for k, v in batch.items()}


def probabilities(model, rows, labels, prep, batch_size, device):
    model.eval(); result = []
    with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            block = rows[start:start+batch_size]
            local_labels = labels[start:start+batch_size] if labels is not None else None
            batch = device_batch(collate_response(block, local_labels, prep), device)
            logp = model(batch).float().log_softmax(-1).cpu()
            for row, values in zip(block, logp):
                n = len(row['options']); values = values[:n]
                require(bool(torch.isfinite(values).all()), 'Nonfinite response probabilities')
                result.append((values.exp().tolist(), values.tolist()))
    return result


def metrics(rows, labels, predictions):
    grouped = defaultdict(list)
    for row, label, pred in zip(rows, labels, predictions):
        grouped[row['domain']+'/'+row['task']].append((label['label_index'], pred[0], pred[1]))
    result = {}
    for task, values in grouped.items():
        n = len(values); k = len(values[0][1]); confusion = np.zeros((k,k), dtype=np.int64)
        nll = brier = 0.
        for gold, p, lp in values:
            guess = max(range(k), key=p.__getitem__); confusion[gold, guess] += 1
            nll -= lp[gold]; brier += sum((v - int(j == gold))**2 for j,v in enumerate(p))
        f1 = []
        for j in range(k):
            denom = confusion[j].sum()+confusion[:,j].sum()
            f1.append(float(2*confusion[j,j]/denom) if denom else 0.)
        result[task] = {'n_questions': n, 'accuracy': float(np.trace(confusion)/n),
            'macro_f1': sum(f1)/k, 'per_class_f1': f1, 'confusion': confusion.tolist(),
            'nll': nll/n, 'multiclass_brier_sum': brier/n}
    return {'n_questions': len(rows), 'tasks': result,
        'mean_task_nll': sum(r['nll'] for r in result.values())/len(result),
        'selection_metric': 'mean_task_nll; lower is better; validation only'}


def save_checkpoint(out, model, optimizer, prep, config, epoch, score, best, bad_epochs):
    final = Path(out)/'checkpoints'/f'epoch{epoch}'
    require(not final.exists(), 'Refusing to overwrite an epoch checkpoint')
    temp = final.with_name('.'+final.name+'.tmp.'+str(os.getpid())); temp.mkdir(parents=True)
    torch.save({'state_dict': model.state_dict(), 'optimizer': optimizer.state_dict(),
        'torch_rng': torch.get_rng_state(), 'numpy_rng': np.random.get_state(),
        'python_rng': random.getstate(), 'cuda_rng': torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None,
        'epoch': epoch, 'validation_mean_task_nll': score, 'best_score': best,
        'bad_epochs': bad_epochs}, temp/'model.pt')
    atomic(temp/'preprocessor.json', prep); atomic(temp/'config.json', config)
    atomic(temp/'COMPLETE', {'schema': SCHEMA, 'status': 'PASS', 'epoch': epoch,
        'files_sha256': {p: sha(temp/p) for p in ('model.pt','preprocessor.json','config.json')}})
    os.replace(temp, final)
    return final


def load_checkpoint(path, device='cpu'):
    path = Path(path).resolve(); seal = read(path/'COMPLETE')
    require(seal.get('status') == 'PASS' and seal.get('schema') == SCHEMA, 'Invalid response checkpoint seal')
    require(set(seal['files_sha256']) == {'model.pt','preprocessor.json','config.json'}, 'Checkpoint payload differs')
    for name, expected in seal['files_sha256'].items(): require(sha(path/name) == expected, 'Changed checkpoint payload: '+name)
    config, prep = read(path/'config.json'), read(path/'preprocessor.json')
    require(config['source_sha256'] == source_identity(), 'Response implementation changed')
    state = torch.load(path/'model.pt', map_location='cpu', weights_only=False)
    model = SourceResponseModel(prep, config['architecture'], config['dim'], config['dropout'])
    model.load_state_dict(state['state_dict'], strict=True); model.to(device); model.eval()
    return model, prep, config, state


def train(args):
    forbidden_paths = training_forbidden_paths(args)
    out = Path(args.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    require('test' not in Path(args.train).name.lower() and 'test' not in Path(args.validation).name.lower(),
            'Training may not read a test/source_test directory')
    train_rows, train_labels, train_id = load_split(args.train, args.domain, limit=args.smoke_rows)
    val_rows, val_labels, val_id = load_split(args.validation, args.domain, limit=args.smoke_rows)
    require(not ({r['row_uid'] for r in train_rows} & {r['row_uid'] for r in val_rows}), 'Train/validation UID overlap')
    require(not (set(train_id['events']) & set(val_id['events'])), 'Train/validation target-event overlap')
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device(args.device)
    prep = fit_preprocessor(train_rows, train_labels, args.max_history, args.feature_buckets, args.metadata_tokens)
    config = {k:v for k,v in vars(args).items() if k not in ('func','resume')}
    config.update(schema=SCHEMA, out=str(out), train_identity=train_id, validation_identity=val_id,
        source_sha256=source_identity(), upstream=UPSTREAM[args.architecture],
        display_name=args.architecture.upper()+'-response (categorical architecture adaptation)',
        test_access='none; training parser accepts no test argument',
        forbidden_paths=forbidden_paths, isolation='irreversible sys.audit open guard, resolved paths and descendants',
        production_result_eligible=not bool(args.smoke_rows),
        feature_fitting='train only; validation contributes no ID vocabulary or metadata vocabulary',
        selection='minimum validation mean_task_nll; ties keep earlier epoch',
        exposure_scope='source-domain in-domain control; no claim of seven-domain zero-shot',
        test_selection=False, objective='unweighted native categorical cross entropy on raw option logits')
    if (out/'COMPLETE').exists():
        require(args.resume and read(out/'config.json') == config, 'Completed run/configuration is immutable')
        load_checkpoint(read(out/'COMPLETE')['best_checkpoint'], device)
        print(json.dumps({'status':'already_complete','out':str(out)}), flush=True)
        return
    if (out/'config.json').exists():
        require(args.resume, 'Existing response run requires --resume')
        require(read(out/'config.json') == config, 'Resumed response configuration differs')
        last = Path((out/'latest_checkpoint.txt').read_text().strip())
        model, restored_prep, saved_config, state = load_checkpoint(last, device)
        require(restored_prep == prep and saved_config == config, 'Resume preprocessing/configuration differs')
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        optimizer.load_state_dict(state['optimizer']); torch.set_rng_state(state['torch_rng'])
        np.random.set_state(state['numpy_rng']); random.setstate(state['python_rng'])
        if state.get('cuda_rng') is not None: torch.cuda.set_rng_state_all(state['cuda_rng'])
        start, best = state['epoch'], state['best_score']
        bad_epochs = int(state['bad_epochs'])
    else:
        require(not args.resume, 'Cannot resume an uninitialized response run')
        model = SourceResponseModel(prep, args.architecture, args.dim, args.dropout).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        start, best, bad_epochs = 0, float('inf'), 0
        atomic(out/'config.json', config); atomic(out/'preprocessor.json', prep)
    for epoch in range(start, args.epochs):
        if bad_epochs >= args.patience: break
        t = time.monotonic(); model.train(); total_loss = 0.
        order = torch.randperm(len(train_rows), generator=torch.Generator().manual_seed(args.seed+epoch)).tolist()
        for offset in range(0, len(order), args.batch_size):
            indices = order[offset:offset+args.batch_size]
            batch = device_batch(collate_response([train_rows[i] for i in indices], [train_labels[i] for i in indices], prep), device)
            optimizer.zero_grad(set_to_none=True); logits = model(batch)
            loss = F.cross_entropy(logits.float(), batch['labels'])
            require(bool(torch.isfinite(loss)), 'Nonfinite response training loss')
            loss.backward(); norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            optimizer.step(); model.enforce_padding_zero_(); total_loss += float(loss.detach())*len(indices)
            if offset == 0 or offset//args.batch_size % 100 == 0:
                print(json.dumps({'event':'train','time':now(),'architecture':args.architecture,
                    'domain':args.domain,'epoch':epoch+1,'questions':offset+len(indices),
                    'n_train':len(order),'loss':float(loss.detach()),'grad_norm':float(norm)}), flush=True)
        preds = probabilities(model, val_rows, val_labels, prep, args.batch_size, device)
        report = metrics(val_rows, val_labels, preds); value = report['mean_task_nll']
        improved = value < best; best = min(best, value)
        bad_epochs = 0 if improved else bad_epochs+1
        checkpoint = save_checkpoint(out, model, optimizer, prep, config, epoch+1, value, best, bad_epochs)
        (out/'latest_checkpoint.txt').write_text(str(checkpoint)+'\n')
        if improved: (out/'best_checkpoint.txt').write_text(str(checkpoint)+'\n')
        atomic(out/f'validation_epoch{epoch+1}.json', report)
        event = {'event':'epoch_complete','time':now(),'epoch':epoch+1,'train_nll':total_loss/len(order),
            'validation_mean_task_nll':value,'best_validation_nll':best,'checkpoint':str(checkpoint),
            'elapsed_seconds':time.monotonic()-t}
        with (out/'training.jsonl').open('a') as f: f.write(json.dumps(event, allow_nan=False)+'\n')
        print(json.dumps(event), flush=True)
        if bad_epochs >= args.patience: break
    atomic(out/'COMPLETE', {'schema':SCHEMA,'status':'PASS','time':now(),
        'best_checkpoint':(out/'best_checkpoint.txt').read_text().strip(),
        'best_validation_nll':best,'test_read':False,'production_result_eligible':config['production_result_eligible'],
        'files_sha256':{str(p.relative_to(out)):sha(p) for p in [
            *(out/name for name in ('config.json','preprocessor.json','best_checkpoint.txt','latest_checkpoint.txt','training.jsonl')),
            *sorted(out.glob('validation_epoch*.json')),
            *sorted(out.glob('checkpoints/epoch*/COMPLETE'))]}})


def predict(args):
    # Prediction accepts inputs only. Even an accidental library access to its
    # label sidecar is rejected before checkpoint loading or inference.
    install_open_guard([Path(args.inputs).resolve().parent/'labels.jsonl'])
    model, prep, config, state = load_checkpoint(args.checkpoint, args.device)
    require(config['production_result_eligible'] or args.allow_smoke, 'Smoke weights cannot be reported as a production baseline')
    # Deliberately do not resolve, stat, hash, or open a label sidecar here.
    rows = []
    with Path(args.inputs).open() as f:
        for line in f:
            row = json.loads(line)
            if row['domain'] == config['domain']: rows.append(row)
    require(rows, 'No source-domain rows in prediction input; cross-domain IDs are not a valid zero-shot baseline')
    require(len({r['row_uid'] for r in rows}) == len(rows), 'Duplicate prediction UID')
    seen = set(config['train_identity']['events']) | set(config['validation_identity']['events'])
    require(not {event_key(row) for row in rows}.intersection(seen),
            'Final prediction input overlaps training or checkpoint-selection target events')
    preds = probabilities(model, rows, None, prep, args.batch_size, args.device)
    output = Path(args.output); require(not output.exists(), 'Refusing to overwrite frozen predictions')
    output.parent.mkdir(parents=True, exist_ok=True)
    predict_config = {'schema':SCHEMA+'_prediction','checkpoint':str(Path(args.checkpoint).resolve()),
        'checkpoint_complete_sha256':sha(Path(args.checkpoint)/'COMPLETE'), 'input_sha256':sha(args.inputs),
        'model':{'architecture':config['architecture'],'domain':config['domain']},
        'source_sha256':source_identity(),'n_rows':len(rows),'production_result_eligible':config['production_result_eligible']}
    atomic(output.with_name(output.name+'.config.json'), predict_config)
    config_sha = digest_object(predict_config)
    temp = output.with_name(output.name+'.tmp.'+str(os.getpid()))
    with temp.open('w') as f:
        for row, (p, lp) in zip(rows, preds):
            result = {'schema':'conditional_usersim_baseline_prediction_v1','row_uid':row['row_uid'],
                'id':row['id'],'domain':row['domain'],'dataset':row['dataset'],'task':row['task'],
                'user_id':row['user_id'],'model':predict_config['model'],'status':'success',
                'input_row_sha256':digest_object(row),'config_sha256':config_sha,
                'probabilities':p,'log_probabilities':lp,'prediction_index':max(range(len(p)),key=p.__getitem__),
                'context_audit':{'history_limit':prep['max_history'],'features':'supplied history+target metadata only'},
                'exposure_audit':{'training_domains':[config['domain']],'test_labels_read':False,'selection':'source validation only'}}
            result['record_sha256'] = digest_object(result)
            f.write(json.dumps(result, ensure_ascii=False, allow_nan=False)+'\n')
        f.flush(); os.fsync(f.fileno())
    os.replace(temp, output)
    atomic(output.with_name(output.name+'.COMPLETE.json'), {'schema':SCHEMA+'_prediction',
        'status':'PASS','n_rows':len(rows),'n_failures':0,'output_sha256':sha(output),
        'config_sha256':config_sha,'production_result_eligible':config['production_result_eligible'],
        'test_labels_read':False})


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__); commands = p.add_subparsers(dest='command', required=True)
    t = commands.add_parser('train'); t.add_argument('--train', required=True); t.add_argument('--validation', required=True)
    t.add_argument('--out', required=True); t.add_argument('--domain', choices=('kuaisar','movielens'), required=True)
    t.add_argument('--architecture', choices=ARCHITECTURES, required=True); t.add_argument('--device', default='cpu')
    t.add_argument('--epochs', type=int, default=3); t.add_argument('--patience', type=int, default=2)
    t.add_argument('--batch-size', type=int, default=256); t.add_argument('--dim', type=int, default=32)
    t.add_argument('--max-history', type=int, default=512); t.add_argument('--metadata-tokens', type=int, default=24)
    t.add_argument('--feature-buckets', type=int, default=8192); t.add_argument('--lr', type=float, default=.001)
    t.add_argument('--weight-decay', type=float, default=.000001); t.add_argument('--dropout', type=float, default=.1)
    t.add_argument('--seed', type=int, default=20261022); t.add_argument('--smoke-rows', type=int, default=0)
    t.add_argument('--forbidden-path', action='append', default=[],
        help='Extra file/directory denied by the irreversible training open guard (repeatable)')
    t.add_argument('--resume', action='store_true'); t.set_defaults(func=train)
    e = commands.add_parser('predict'); e.add_argument('--checkpoint', required=True); e.add_argument('--inputs', required=True)
    e.add_argument('--output', required=True); e.add_argument('--device', default='cpu'); e.add_argument('--batch-size', type=int, default=128)
    e.add_argument('--allow-smoke', action='store_true'); e.set_defaults(func=predict)
    args = p.parse_args(argv)
    if args.command == 'train':
        require(1 <= args.epochs <= 3 and args.patience >= 1 and args.smoke_rows >= 0, 'Invalid fixed response training budget')
        require(args.max_history >= 1 and args.dim >= 4 and args.dim % 2 == 0 and args.batch_size >= 1, 'Invalid response model dimensions')
        require(args.feature_buckets >= 1 and args.metadata_tokens >= 1 and args.lr > 0 and
                args.weight_decay >= 0 and 0 <= args.dropout < 1, 'Invalid response optimization settings')
    else:
        require(args.batch_size >= 1, 'Invalid prediction batch size')
    args.func(args)


if __name__ == '__main__': main()
