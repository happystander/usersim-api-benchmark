"""Read completed response metrics only through their real producer closure."""
from pathlib import Path
import json
import hashlib


def require(ok, message):
    if not ok: raise ValueError(message)


def read(path): return json.loads(Path(path).read_text())


def current_hash(path, evidence):
    path = Path(path).resolve()
    key = str(path)
    if key not in evidence:
        h = hashlib.sha256()
        with path.open('rb') as f:
            for block in iter(lambda: f.read(8 << 20), b''): h.update(block)
        evidence[key] = h.hexdigest()
    return evidence[key]


def sealed_files(directory, marker, evidence):
    directory = Path(directory).resolve()
    require(marker['status'] in ('PASS', 'PARTIAL'), 'Producer is not complete')
    for name, expected in marker['files_sha256'].items():
        path = (directory / name).resolve()
        require(not Path(name).is_absolute() and path.is_relative_to(directory) and
                current_hash(path, evidence) == expected, 'Changed/escaping sealed producer file')


def verify_metric_sources(metric, inputs, labels, predictions, rows, evidence, *, original_input_sha=None):
    inputs, labels = Path(inputs).resolve(), Path(labels).resolve()
    expected_inputs = current_hash(inputs, evidence)
    require(metric['schema'] == 'usersim_baseline_metrics_v1' and metric['status'] == 'PASS' and
            metric['n_questions'] == rows, 'Metric denominator/schema differs')
    sources = metric['sources_sha256']
    require((original_input_sha or sources['inputs']) == expected_inputs and
            sources['labels'] == current_hash(labels, evidence), 'Metric current input/GT hashes differ')
    expected = {str(Path(p).resolve()): current_hash(p, evidence) for p in predictions}
    require(sources['predictions'] == expected, 'Metric current prediction hashes differ')
    return {'original_inputs_sha256': expected_inputs, 'metric_inputs_sha256': sources['inputs'],
        'labels_sha256': sources['labels'], 'predictions_sha256': expected,
        'matched_input_bridge_verified': bool(original_input_sha)}


def verified_new_response(folder, data, rows, evidence):
    folder, data = Path(folder).resolve(), Path(data).resolve()
    pred = folder / 'predictions.jsonl'
    seal_path = folder / 'predictions.jsonl.COMPLETE.json'
    audit_path = folder / 'independent_audit.json'
    audit_seal_path = folder / 'independent_audit.json.COMPLETE.json'
    config_path = folder / 'predictions.jsonl.config.json'
    seal, audit_seal, audit, config = map(read, (seal_path, audit_seal_path, audit_path, config_path))
    require(seal['status'] == audit_seal['status'] == audit['status'] == 'PASS' and
            seal['n_failures'] == 0 and seal['n_rows'] == rows and
            seal['production_result_eligible'] is True and seal['test_labels_read'] is False and
            audit['production_result_eligible'] is True and audit['heldout_labels_read'] is False,
            'New response producer/audit is not a complete production result')
    require(seal['output_sha256'] == current_hash(pred, evidence) and
            audit_seal['output_sha256'] == current_hash(audit_path, evidence), 'Response prediction/audit seal changed')
    audited = audit['prediction']
    require(Path(audited['inputs']).resolve() == data / 'inputs.jsonl' and
            Path(audited['predictions']).resolve() == pred and audited['n_rows'] == rows and
            audited['inputs_sha256'] == current_hash(data / 'inputs.jsonl', evidence) and
            audited['predictions_sha256'] == current_hash(pred, evidence) and
            audited['prediction_complete_sha256'] == current_hash(seal_path, evidence) and
            audited['exact_uid_and_order_coverage'] is True and audited['all_records_sealed'] is True and
            audited['training_validation_event_overlap'] == 0, 'Audit input/output/UID closure differs')
    require(config['input_sha256'] == audited['inputs_sha256'] and config['n_rows'] == rows and
            config['checkpoint'] == audit['training']['selected_checkpoint'] and
            config['checkpoint_complete_sha256'] == audit['training']['selected_checkpoint_complete_sha256'],
            'Prediction is not the independently audited validation-only checkpoint')
    require(config['model'] == {'architecture':audit['architecture'],'domain':audit['domain']} and
            folder.parent.name == audit['architecture']+'_'+audit['domain'] and
            Path(audit['training']['run']).resolve() == folder.parent,
            'Response audit belongs to another model/run')
    audit_code = Path(__file__).with_name('audit_response_mtl_run.py')
    require(audit['audit_source_sha256'] == audit_seal['audit_source_sha256'] == current_hash(audit_code,evidence),
            'Independent audit implementation differs')
    checkpoint = Path(config['checkpoint']).resolve()
    require(current_hash(checkpoint/'COMPLETE',evidence) == config['checkpoint_complete_sha256'],
            'Selected checkpoint seal changed')
    sealed_files(checkpoint,read(checkpoint/'COMPLETE'),evidence)
    from decider_usersim.response_baselines import digest_object
    require(seal['config_sha256'] == digest_object(config), 'Response config checksum differs')
    metric_path = folder / 'metrics.json'
    metric = read(metric_path)
    bridge = verify_metric_sources(metric, data / 'inputs.jsonl', data / 'labels.jsonl', [pred], rows, evidence)
    for path in (seal_path, audit_seal_path, audit_path, config_path, metric_path): current_hash(path, evidence)
    return metric, {'path': str(metric_path), 'sha256': current_hash(metric_path, evidence), 'json_pointer': ''}, bridge


def closed_matched_reference_registry(base, evidence):
    directory = Path(base).resolve() / 'runs/source_main_supplement_recovery_v3'
    aggregate, recovery = read(directory / 'COMPLETE.json'), read(directory / 'RECOVERY_COMPLETE.json')
    require(aggregate['schema'] == 'usersim_source_matched_supplement_v1' and
            aggregate['status'] == 'PASS' and aggregate['registered_models'] == aggregate['eligible_models'] == 7 and
            aggregate['registry_entries'] == 10 and recovery['status'] == 'PASS' and
            recovery['schema'] == 'usersim_source_post_gpu_config_alias_recovery_v3_complete' and
            recovery['aggregate_complete_sha256'] == current_hash(directory / 'COMPLETE.json', evidence),
            'Matched reference recovery is not complete and closed')
    require(recovery['eligible_models']==7 and recovery['registry_entries']==10 and
            recovery['registration_sha256']==current_hash(directory/'recovery_registration.json',evidence),
            'Matched reference recovery registration differs')
    for name,expected in recovery['files_sha256'].items():
        path=Path(name) if Path(name).is_absolute() else directory/name
        require(current_hash(path,evidence)==expected,'Recovered reference technical payload changed')
    sealed_files(directory, aggregate, evidence)
    require(aggregate['files_sha256']['registry.json'] == current_hash(directory / 'registry.json', evidence),
            'Reference registry is not sealed by recovery aggregate')
    comparison = directory / 'comparison'
    marker_path = comparison / 'COMPLETE'
    require(aggregate['evidence_sha256'][str(marker_path)] == current_hash(marker_path, evidence),
            'Reference comparison COMPLETE is not pinned by aggregate')
    marker = read(marker_path)
    sealed_files(comparison, marker, evidence)
    registry_path = directory / 'registry.json'
    require(marker['registry_sha256'] == current_hash(registry_path, evidence), 'Reference comparison registry differs')
    payload_path = comparison / 'comparison.json'
    payload = read(payload_path)
    require(payload['status'] == 'PASS' and payload['registry_sha256'] == current_hash(registry_path, evidence),
            'Reference comparison payload changed')
    for path, expected in payload['source_sha256'].items():
        require(current_hash(path, evidence) == expected, 'Reference comparison source changed')
    entries = read(registry_path)['entries']
    require(len(entries) == len(payload['entries']) == 10, 'Reference registry scope differs')
    for path in (directory / 'RECOVERY_COMPLETE.json', directory / 'COMPLETE.json', marker_path):
        current_hash(path, evidence)
    return entries, payload, payload_path


def verified_matched_reference(entry, comparison, payload_path, data, rows, evidence):
    """metrics_path may be absent: canonical metrics are embedded in comparison."""
    payload_path = Path(payload_path).resolve()
    value = comparison['entries'][entry['key']]
    metric = value['metrics']
    data = Path(data).resolve()
    require(Path(entry['input_path']).resolve() == data / 'inputs.jsonl' and
            Path(entry['label_path']).resolve() == data / 'labels.jsonl', 'Reference input/GT path differs')
    bridge = verify_metric_sources(metric, data / 'inputs.jsonl', data / 'labels.jsonl',
        entry['prediction_paths'], rows, evidence, original_input_sha=value['original_inputs_sha256'])
    # Compact scorer inputs are a different byte representation. Their exact
    # hash must itself be part of the sealed comparison's input evidence.
    key = hashlib.sha256(str((data / 'inputs.jsonl').resolve()).encode()).hexdigest()[:16]
    compact = payload_path.parent / 'cohorts' / (key + '.inputs.jsonl')
    require(current_hash(compact, evidence) == metric['sources_sha256']['inputs'],
            'Compact scorer inputs differ from the closed metric')
    return metric, {'path': str(payload_path), 'sha256': current_hash(payload_path, evidence),
        'json_pointer': '/entries/' + entry['key'] + '/metrics',
        'declared_metrics_path_may_be_absent': entry['metrics_path']}, bridge
