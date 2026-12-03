#!/usr/bin/env python3
"""Audit the author's released CSVs without assuming the paper's split claims.

No training, ranking, tokenization, or GPU use. Visible duplicate windows and
item overlap are distinguished from verifiable physical-event contamination.
"""
from __future__ import annotations
import argparse
import ast
from collections import Counter, defaultdict
import csv
from contextlib import redirect_stdout
import hashlib
import json
import io
import math
from pathlib import Path
import re
import subprocess
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / 'archives/l20_return_20261015/root'
CATEGORIES = {'amazon_games': 'Video_Games', 'amazon_office': 'Office_Products',
              'amazon_industrial': 'Industrial_and_Scientific'}
PAPER_COUNTS = {'amazon_games': (3858, 49133, 6142, 6142),
                'amazon_office': (3459, 38924, 4866, 4866),
                'amazon_industrial': (3686, 36259, 4533, 4533)}
USER_KEYS = ('user_id', 'reviewerID', 'reviewer_id', 'user')
TIME_KEYS = ('target_timestamp', 'timestamp', 'unixReviewTime', 'review_time', 'time')
EVENT_KEYS = ('target_source_id', 'source_id', 'event_id', 'review_id')
ASIN = re.compile(r'^[A-Z0-9]{10}$')
csv.field_size_limit(1 << 29)


def require(value, message):
    if not value: raise ValueError(message)


def canonical(value): return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
def sha(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 << 20), b''): result.update(block)
    return result.hexdigest()
def atomic(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp'); temp.write_bytes(canonical(value) + b'\n'); temp.replace(path)
def list_value(value):
    result = ast.literal_eval(value) if isinstance(value, str) else value
    require(isinstance(result, (tuple, list)), 'History must be a literal list')
    return [str(item) for item in result]
def first(row, keys):
    return next((row[key] for key in keys if row.get(key) not in (None, '')), None)
def timestamp(value):
    if value is None: return None
    try:
        number = float(value)
        if not math.isfinite(number): return None
        return round(number * 1000) if abs(number) < 1e11 else round(number)
    except (ValueError, TypeError): return None


def discover(data):
    data = Path(data).resolve(); result = {}
    for domain, category in CATEGORIES.items():
        found = {}
        for split, aliases in [('train', ('train',)), ('validation', ('valid', 'validation', 'val')), ('test', ('test',))]:
            candidates = [path for path in data.rglob(category + '*.csv')
                          if path.parent.name.lower() in aliases]
            preferred = [path for path in candidates if path.name == category + '_5_2016-10-2018-11.csv']
            candidates = preferred or candidates
            require(len(candidates) == 1, f'Need one author {domain}/{split} CSV: {candidates}')
            found[split] = candidates[0]
        info = [p for p in data.rglob(category + '*.txt') if p.parent.name == 'info']
        require(len(info) == 1, 'Need one original SID catalog for ' + domain)
        found['info'] = info[0]
        for name, suffix in [('index', '.index.json'), ('items', '.item.json')]:
            paths = list(data.rglob(category + suffix))
            require(len(paths) <= 1, 'Ambiguous author ' + name)
            if paths: found[name] = paths[0]
        result[domain] = found
    return result


def catalog(info, index=None, items=None):
    sid_to_ids = defaultdict(set); counts = Counter(); malformed = []
    with Path(info).open() as handle:
        for line_no, line in enumerate(handle, 1):
            fields = line.rstrip('\r\n').split('\t')
            if len(fields) < 3 or not fields[0].strip(): malformed.append(line_no); continue
            sid, external = fields[0].strip(), fields[-1].strip()
            counts[sid] += 1; sid_to_ids[sid].add(external)
    payload = {'n_rows': sum(counts.values()), 'n_unique_sids': len(counts),
               'malformed_line_count': len(malformed), 'malformed_line_examples': malformed[:5],
               'duplicate_sid_row_count': sum(n-1 for n in counts.values()),
               'sid_collision_groups': sum(len(ids) > 1 for ids in sid_to_ids.values()),
               'sid_collision_examples': [{'sid': sid, 'ids': sorted(ids)} for sid, ids in sid_to_ids.items() if len(ids)>1][:5],
               'n_unique_external_ids': len(set().union(*sid_to_ids.values())) if sid_to_ids else 0,
               'n_raw_asin_ids': sum(bool(ASIN.fullmatch(value)) for ids in sid_to_ids.values() for value in ids)}
    if index:
        mapping = json.loads(Path(index).read_text())
        flattened = {str(item): ''.join(map(str, codes)) for item, codes in mapping.items()}
        three = {str(item): ''.join(map(str, codes[:3])) for item, codes in mapping.items()}
        payload.update(index_item_count=len(mapping), index_full_sid_catalog_coverage=sum(sid in sid_to_ids for sid in flattened.values()),
                       index_first_three_sid_catalog_coverage=sum(sid in sid_to_ids for sid in three.values()),
                       index_full_sid_collision_groups=sum(n>1 for n in Counter(flattened.values()).values()),
                       index_code_lengths=dict(Counter(len(codes) for codes in mapping.values())))
    if items:
        metadata = json.loads(Path(items).read_text()); payload['metadata_item_count'] = len(metadata)
        payload['metadata_rows_with_raw_asin'] = sum(isinstance(row,dict)
            and isinstance(row.get('asin',row.get('parent_asin')),str)
            and bool(ASIN.fullmatch(row.get('asin',row.get('parent_asin')))) for row in metadata.values())
    return payload, sid_to_ids


def audit_domain(paths):
    cat, sid_to_ids = catalog(paths['info'], paths.get('index'), paths.get('items'))
    index_map = json.loads(Path(paths['index']).read_text()) if paths.get('index') else {}
    item_to_sid = {str(item): ''.join(map(str, codes[:3])) for item,codes in index_map.items()}
    split_stats = {}; signatures = {}; model_pairs = {}; physical = {}; target_asins = {}; ranges = {}
    history_sids = {}; target_sids = {}; user_targets = {}; available_columns = {}
    for split in ('train', 'validation', 'test'):
        exact = Counter(); pairs = Counter(); events = Counter(); lengths = Counter(); users = set()
        targets = set(); histories = set(); target_external = set(); known_sid_missing = Counter()
        time_ranges = {}; user_items = set(); checks = Counter()
        n = repeated = first_repeat = with_user = with_time = with_event = 0
        with Path(paths[split]).open(newline='') as handle:
            reader = csv.DictReader(handle); columns = reader.fieldnames
            require(columns and 'history_item_sid' in columns and 'item_sid' in columns, 'Author CSV missing expected SID fields')
            available_columns[split] = columns
            for row in reader:
                history, target = list_value(row['history_item_sid']), row['item_sid'].strip()
                lengths[len(history)] += 1; histories.update(history); targets.add(target)
                checks['collision_target_rows'] += int(len(sid_to_ids.get(target, ())) > 1)
                if 'item_id' in row and item_to_sid:
                    checks['target_item_id_checked_rows'] += 1
                    checks['unknown_target_item_ids'] += int(str(row['item_id']) not in item_to_sid)
                    checks['target_item_id_sid_mismatch_rows'] += int(item_to_sid.get(str(row['item_id'])) != target)
                if 'history_item_id' in row and item_to_sid:
                    history_ids = list_value(row['history_item_id'])
                    checks['history_item_id_checked_rows'] += 1
                    checks['history_item_id_sid_mismatch_rows'] += int([item_to_sid.get(x) for x in history_ids] != history)
                repeated += target in history; first_repeat += bool(history) and target == history[-1]
                for sid in (*history, target):
                    if sid not in sid_to_ids: known_sid_missing[sid] += 1
                external = sid_to_ids.get(target, set()); target_external.update(x for x in external if ASIN.fullmatch(x))
                uid = first(row, USER_KEYS); time = timestamp(first(row, TIME_KEYS)); event = first(row, EVENT_KEYS)
                with_user += uid is not None; with_time += time is not None; with_event += event is not None
                if uid is not None:
                    users.add(uid); user_items.add((uid, target))
                    if time is not None:
                        old = time_ranges.setdefault(uid, [time, time]); old[0] = min(old[0], time); old[1] = max(old[1], time)
                if event is not None: events[('source_id', event)] += 1
                elif uid is not None and time is not None and external:
                    events[('user_item_time', uid, tuple(sorted(external)), time)] += 1
                logical = {key: value for key, value in row.items() if not key.startswith('Unnamed:')}
                exact[hashlib.sha256(canonical(logical)).hexdigest()] += 1
                pairs[(tuple(history), target)] += 1; n += 1
        signatures[split], model_pairs[split], physical[split] = exact, pairs, events
        target_asins[split], ranges[split], history_sids[split], target_sids[split] = target_external, time_ranges, histories, targets
        user_targets[split] = user_items
        split_stats[split] = {'n_rows': n, 'columns': columns, 'history_length_counts': dict(sorted(lengths.items())),
            'min_history': min(lengths) if lengths else None, 'max_history': max(lengths) if lengths else None,
            'history_longer_than_10_count': sum(v for k,v in lengths.items() if k>10),
            'target_in_history_count': repeated, 'target_equals_last_history_count': first_repeat,
            'exact_duplicate_rows_ignoring_csv_export_index': sum(v-1 for v in exact.values()),
            'duplicate_visible_history_target_pairs': sum(v-1 for v in pairs.values()),
            'unique_users': len(users), 'rows_with_user_identity': with_user, 'rows_with_numeric_target_timestamp': with_time,
            'rows_with_event_source_id': with_event, 'unknown_sid_occurrences': sum(known_sid_missing.values()),
            'unknown_sid_examples': dict(known_sid_missing.most_common(5)), 'raw_target_asin_count': len(target_external)}
        split_stats[split]['item_id_sid_mapping_checks'] = dict(checks)
    comparisons = {}
    for left, right in [('train','validation'), ('train','test'), ('validation','test')]:
        intersect = set(signatures[left]) & set(signatures[right]); model_intersect = set(model_pairs[left]) & set(model_pairs[right])
        common_users = set(ranges[left]) & set(ranges[right])
        comparisons[left+'__'+right] = {
            'shared_exact_rows_ignoring_csv_export_index': len(intersect),
            'right_rows_with_exact_left_row': sum(signatures[right][key] for key in intersect),
            'shared_visible_history_target_pairs': len(model_intersect),
            'right_rows_with_seen_supervised_visible_pair': sum(model_pairs[right][key] for key in model_intersect),
            'shared_verifiable_physical_events': len(set(physical[left]) & set(physical[right])),
            'physical_event_identity_available_both_splits': bool(physical[left]) and bool(physical[right]),
            'users_with_numeric_times_in_both_splits': len(common_users),
            'users_violating_strict_cross_split_chronology': sum(ranges[left][uid][1] >= ranges[right][uid][0] for uid in common_users),
            'same_user_target_item_pairs': len(user_targets[left] & user_targets[right]),
            'target_sid_item_overlap': len(target_sids[left] & target_sids[right]),
            'right_target_sid_items_appearing_in_left_histories': len(target_sids[right] & history_sids[left]),
            'interpretation': 'Shared catalog items or overlapping histories alone do not prove leaked target events; visible identical input+GT pairs are reported separately.'}
    all_pair_sets = {split: set(model_pairs[split]) for split in model_pairs}
    # Detect a held-out complete history+GT sequence present contiguously inside
    # a training window. This is a visible-window audit, not an event-ID proof.
    heldout_sequences = {tuple(history)+(target,) for split in ('validation','test') for history,target in all_pair_sets[split]}
    embedded = set()
    for history, target in all_pair_sets['train']:
        seq = tuple(history)+(target,)
        for size in range(2, len(seq)+1):
            for start in range(len(seq)-size+1):
                part=seq[start:start+size]
                if part in heldout_sequences: embedded.add(part)
    heldout_embedded = {split: sum(count for (history,target),count in model_pairs[split].items()
                                   if tuple(history)+(target,) in embedded) for split in ('validation','test')}
    chronology_verified = all(v['rows_with_user_identity'] == v['n_rows'] and v['rows_with_numeric_target_timestamp'] == v['n_rows']
                              for v in split_stats.values())
    result = {'catalog': cat, 'splits': split_stats, 'cross_split': comparisons,
              'heldout_visible_sequence_embedded_in_training_window_rows': heldout_embedded,
              'per_user_chronological_split_verifiable': chronology_verified,
              'chronology_limit': None if chronology_verified else 'Author CSV lacks complete raw user/time identity; per-user chronology and physical-event disjointness cannot be independently established.',
              'five_core_verifiable': False,
              'five_core_limit': 'Sliding-window CSVs repeat interactions; raw user-item event graph is required to verify iterative 5-core independently.'}
    return result, target_asins


def metrics(records):
    require(bool(records), 'Empty metric fixture')
    totals = Counter()
    for row in records:
        values = row['predict']; target = str(row['output']).strip(' \n"')
        rank = next((i+1 for i,x in enumerate(values) if str(x).strip('"\n').strip() == target), None)
        for k in (1,5,10):
            totals['recall_at_'+str(k)] += int(rank is not None and rank<=k)
            if k>1: totals['ndcg_at_'+str(k)] += 1/math.log2(rank+1) if rank is not None and rank<=k else 0.
        totals['mrr_at_10'] += 1/rank if rank is not None and rank<=10 else 0.
    return {key: value/len(records) for key,value in totals.items()}


def metric_regression(repo, out):
    repo, out = Path(repo).resolve(), Path(out).resolve(); out.mkdir(parents=True, exist_ok=True)
    items = [f'<a_{i}>' for i in range(12)]
    records = [{'output': items[0], 'predict': items[:10]},
               {'output': items[5], 'predict': items[:10]},
               {'output': items[11], 'predict': items[:10]}]
    atomic(out/'fixture.json', records)
    (out/'items.txt').write_text(''.join(f'{item}\tFixture {i}\tITEM{i}\n' for i,item in enumerate(items)))
    # Execute the unmodified original function body, avoiding optional CLI-only
    # fire/pandas dependencies. No metric expressions or control flow are edited.
    tree = ast.parse((repo/'calc.py').read_text())
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'gao']
    require(len(functions)==1, 'Official metric function missing or ambiguous')
    namespace = {'np':np,'math':math,'json':json,'tqdm':lambda iterable:iterable}
    exec(compile(ast.Module(body=functions,type_ignores=[]),str(repo/'calc.py'),'exec'),namespace)
    stdout=io.StringIO()
    with redirect_stdout(stdout): namespace['gao'](str(out/'fixture.json'),str(out/'items.txt'))
    official_stdout=stdout.getvalue()
    actual = metrics(records)
    ndcg = re.search(r'NDCG:\s*\[([^\]]+)\]', official_stdout)
    hit = re.search(r'HR\s*\[([^\]]+)\]', official_stdout)
    require(ndcg and hit, 'Cannot parse original calc.py output')
    official_n = list(map(float, ndcg.group(1).split())); official_h = list(map(float, hit.group(1).split()))
    for index,k in enumerate((1,3,5,10)):
        if k in (5,10):
            require(abs(official_n[index]-actual['ndcg_at_'+str(k)])<1e-7
                    and abs(official_h[index]-actual['recall_at_'+str(k)])<1e-7, 'Metric formula differs from author calc.py')
    return {'status':'PASS','n_questions':3,'includes_missing_gt_in_denominator':True,
            'independent_metrics':actual,'official_stdout':official_stdout,'official_calc_path':str(repo/'calc.py'),
            'official_calc_sha256':sha(repo/'calc.py'),'mrr_is_additional_not_paper_primary':True}


def model_exposure(author_asins, sft_config=None, sft_selection=None, rl_train=None):
    evidence = {}; result = {}
    if sft_config and sft_selection:
        config = json.loads(Path(sft_config).read_text()); counts=Counter()
        with Path(sft_selection).open() as handle:
            for line in handle: counts[json.loads(line)['domain']]+=1
        result['sft4375']={'actual_training_domain_counts':dict(counts),
            'config_training_domain_counts':config.get('training_domain_counts'),
            'no_amazon_finetuning_domains':not any('amazon' in domain.lower() for domain in counts),
            'scope':'Audits this fine-tuning data only; foundation-model pretraining exposure is unknown.'}
        require(dict(counts)==config.get('training_domain_counts'), 'SFT selection and config domain counts differ')
        for p in (sft_config,sft_selection):evidence[str(Path(p).resolve())]=sha(p)
    if rl_train:
        counts=Counter(); sets=defaultdict(set)
        with Path(rl_train).open() as handle:
            for line in handle:
                row=json.loads(line); counts[row['domain']]+=1;sets[row['domain']].add(row['target_item_id'])
        result['old_amazon_rl2084']={'training_counts':dict(counts), 'author_heldout_target_item_overlap':{
            domain:{split:{'author_raw_asin_target_items':len(items),
                           'shared_target_item_ids':len(items&sets[domain])} for split,items in splits.items() if split in ('validation','test')}
            for domain,splits in author_asins.items()},
            'physical_target_event_contamination_verified':False,
            'clean_independent_control':False,
            'scope':'Same Amazon domains were used in RL. Catalog/item overlap is not an exact event leakage proof. If author raw user+timestamp mapping is absent, disjointness cannot be certified; do not label this a clean OOD control.'}
        evidence[str(Path(rl_train).resolve())]=sha(rl_train)
    return result,evidence


def compare_parent(paths, parent_data):
    """Byte comparison is stronger evidence than assuming matching filenames."""
    parent=Path(parent_data).resolve();result={};evidence={}
    for domain, members in paths.items():
        checked={}
        for key,path in members.items():
            candidates=list(parent.rglob(path.name)) if parent.exists() else []
            if key in ('train','validation','test'):
                expected=('valid','validation','val') if key=='validation' else (key,)
                candidates=[p for p in candidates if p.parent.name in expected]
            if len(candidates)==1:
                old=candidates[0];digest=sha(old);evidence[str(old)]=digest
                checked[key]={'parent_path':str(old),'author_path':str(path),'same_sha256':digest==sha(path),
                              'parent_sha256':digest,'author_sha256':sha(path)}
            else:checked[key]={'available':False,'matching_parent_files':len(candidates)}
        result[domain]=checked
    return result,evidence


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',required=True);parser.add_argument('--official-repo',required=True)
    parser.add_argument('--out',required=True)
    parser.add_argument('--parent-data',default=str(ROOT/'vendor/MiniOneRec/data/Amazon'))
    parser.add_argument('--sft-config',default=str(ARCHIVE/'runs/decider_joint_sft210k_then_rl50k_20261007/sft/run_config.json'))
    parser.add_argument('--sft-selection',default=str(ARCHIVE/'data/processed/decider_joint_stage1_stage2_210k_20261007/train_selection.jsonl'))
    parser.add_argument('--rl-train',default=str(ARCHIVE/'data/processed/decider_amazon_sasrec_candidates_20261011/native/train.rows.jsonl'))
    args=parser.parse_args(argv);out=Path(args.out).resolve();out.mkdir(parents=True,exist_ok=True)
    paths=discover(args.data);domains={};asins={};evidence={str(Path(__file__).resolve()):sha(__file__)}
    extraction_root=Path(args.data).resolve().parent
    extraction_path=extraction_root/'extraction_manifest.json'
    extraction=None
    if extraction_path.exists():
        marker=extraction_root/'EXTRACTION_COMPLETE';proof=json.loads(marker.read_text())
        require(proof.get('status')=='PASS' and proof.get('manifest_sha256')==sha(extraction_path),
                'Official extraction source seal changed')
        extraction=json.loads(extraction_path.read_text())
        require(extraction.get('status')=='PASS','Official extraction is incomplete')
        evidence.update({str(p):sha(p) for p in (extraction_path,marker)})
        members={row['member']:row['sha256'] for row in extraction['original_members'] if row.get('selected')}
        for files in paths.values():
            for path in files.values():
                require(members.get(str(path.relative_to(extraction_root)))==sha(path),
                        'Audited CSV/catalog differs from exact official ZIP member')
    for domain, files in paths.items():
        domains[domain],asins[domain]=audit_domain(files)
        expected=PAPER_COUNTS[domain]
        actual=(domains[domain]['catalog']['n_rows'],*(domains[domain]['splits'][split]['n_rows'] for split in ('train','validation','test')))
        domains[domain]['paper_counts']={'catalog_items':expected[0],'train':expected[1],'validation':expected[2],'test':expected[3]}
        domains[domain]['author_files_match_paper_table1_counts']=actual==expected
        domains[domain]['paths']={key:str(path) for key,path in files.items()}
        evidence.update({str(path):sha(path) for path in files.values()})
    exposure,extra=model_exposure(asins,args.sft_config,args.sft_selection,args.rl_train);evidence.update(extra)
    parent_comparison,extra=compare_parent(paths,args.parent_data);evidence.update(extra)
    regression=metric_regression(args.official_repo,out/'metric_fixture')
    evidence[str(Path(regression['official_calc_path']))]=regression['official_calc_sha256']
    for name in ('README.md','split.py','evaluate_Qwen3.py','evaluate_Qwen3.sh','data_Qwen3.py','evaluate_Qwen3_think.py'):
        path=Path(args.official_repo).resolve()/name;evidence[str(path)]=sha(path)
    for name in ('process.py','amazon18_data_process.py'):
        path=Path(args.parent_data).resolve().parent/name
        if path.exists():evidence[str(path)]=sha(path)
    commit=subprocess.run(['git','-C',args.official_repo,'rev-parse','HEAD'],capture_output=True,text=True,check=True).stdout.strip()
    payload={'schema':'sidreasoner_author_protocol_audit_v1','status':'PASS','official_commit':commit,
       'paper_url':'https://arxiv.org/html/2603.23183v2#S4.SS1.SSS1','domains':domains,'model_exposure':exposure,
       'official_archive_sha256':extraction.get('archive_sha256') if extraction else None,
       'parent_minionerec_byte_comparison':parent_comparison,
       'split_interpretation':'Use released split bytes unchanged. Paper describes per-user temporal 8:1:1; parent preprocessing globally sorts constructed windows by target timestamp then takes 80/10/10. Without raw timestamps, these author CSVs cannot independently establish the claimed chronology.',
       'user_id_namespace':'Released user IDs may be independently encoded per domain; do not infer cross-domain raw-user equality from matching strings.',
       'metric_regression':regression,
       'code_protocol':{'full_catalog_sid_trie':True,'seen_item_mask':False,'gt_injection':False,'num_beams':10,
                        'length_penalty':0.0,'default_dedup':False,'primary_metrics':['recall_at_5','recall_at_10','ndcg_at_5','ndcg_at_10'],
                        'raw_to_window_split_preprocessing_released':False},
       'status_meaning':'PASS means audit completed and metric fixture matched; it does not certify unobservable chronology or absence of contamination.',
       'evidence_sha256':evidence}
    atomic(out/'author_protocol_audit.json',payload)
    atomic(out/'COMPLETE',{'status':'PASS','schema':payload['schema'],'files_sha256':{'author_protocol_audit.json':sha(out/'author_protocol_audit.json')},'evidence_sha256':evidence})
    print(json.dumps({'status':'PASS','audit':str(out/'author_protocol_audit.json'),
                      'counts':{d:{s:v['n_rows'] for s,v in a['splits'].items()} for d,a in domains.items()}}))


if __name__=='__main__':main()
