"""One fixed local allocation's source-bound handover; no GPU operations."""
from datetime import datetime
import hashlib
import json
from pathlib import Path

CAMPAIGN = Path('/data3/lyq/decider_component_ablations_20261201')
RECOVERY = CAMPAIGN / 'recovery_20261202'
ALLOCATION_ID = '2d45bfdfe342e8434ccd4993'
NODE = RECOVERY / 'auto_handoff_v2/node_claims' / ALLOCATION_ID
SESSION = RECOVERY / 'sessions/12f16e5499c4641f813c'
OBSERVER = RECOVERY / 'auto_handoff_v2_recovered_20261203/PROCESS.json'
INITIAL_PINS = {
    'REQUEST.json': '96f50a141c166036c478a19b379cabca29cc34882355e171b49deac95acd4ade',
    'BOOTSTRAP_NVML.json': '33b84ac432864d2e82e4a74b0bb1b072ce390d77c329526783a238b6db8e0157',
    'BOOTSTRAP_CUDA_MAPPING.json': 'a65324ca8750bbd28382c15e21b142eacad8baf1b0af89b54f064ba7ad429d64',
    'TARGET_STARTED.json': 'ef36e63c746eabf59ebc0181bf466900cf83d9f3652989863ebd4e59ce267289',
}
BINDINGS = [
    {'index': 4, 'uuid': 'GPU-8d60af44-36ce-89f9-57bb-28e79e8d6773'},
    {'index': 5, 'uuid': 'GPU-6ebb6041-cc30-5643-e61a-5ef7844858c7'},
]
ARMS = ('no_rhfc', 'no_tiger_soft_prior', 'no_extra_kl', 'injected_weight_1')
SCHEMA = 'decider_owned_allocation_diagnostic_claim_v1'
TREE_SCHEMA = 'decider_owned_gpu_tree_terminal_v1'


def require(value, message):
    if not value: raise ValueError(message)
def read(path): return json.loads(Path(path).read_text())
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def ref(value):
    path = Path(value['path']); require(sha(path) == value['sha256'], 'Evidence bytes differ: ' + str(path)); return path
def identity_key(value): return tuple(value[key] for key in ('pid', 'uid', 'start_ticks'))
def fresh(at, maximum=240):
    age = (datetime.now().astimezone() - datetime.fromisoformat(at)).total_seconds()
    require(0 <= age <= maximum, 'Current own-allocation handover expired')


def initial_allocation(auto):
    """Historical qualification is checked at acquisition time, never re-dated."""
    for name, pin in INITIAL_PINS.items(): require(sha(NODE / name) == pin, 'Fixed09:20 origin evidence differs: ' + name)
    origin = read(NODE / 'REQUEST.json')
    require(origin['claim_id'] == ALLOCATION_ID and origin['node'] == 'local' and origin['mode'] == 'safe-queue'
        and origin['auto_source_sha256'] == '611f0cfb1413eead078db819e042acde7ce04535b33fc01f8397e6308e11d1ec', 'Not the authorized original611 allocation')
    at = datetime.fromisoformat(origin['eligibility_at'])
    require([{'index': r['index'], 'uuid': r['uuid']} for r in origin['gpus']] == BINDINGS
        and all(auto.fresh_candidate(row, set(), at=at) for row in origin['gpus']), 'Original acquisition lacked exact4/5 six-sample/600s qualification')
    mapping = read(NODE / 'BOOTSTRAP_CUDA_MAPPING.json'); nvml = read(NODE / 'BOOTSTRAP_NVML.json')
    require(nvml['status'] == mapping['status'] == 'PASS' and mapping['claim_sha256'] == INITIAL_PINS['REQUEST.json']
        and nvml['claim_sha256'] == INITIAL_PINS['REQUEST.json'], 'Original actual admission was not successful')
    for item in BINDINGS: require(nvml['devices'][str(item['index'])]['UUID'] == item['uuid'], 'Initial NVML UUID differs')
    auto.validate_mapping_proof(mapping['proof'], BINDINGS)
    context = auto.execution_context({'node': 'local', 'node_readiness': origin['node_readiness']})
    require(context['hostname'] == mapping['host'] and context['boot_id'] == mapping['boot_id'], 'Allocation host/boot changed')
    return origin, context


def epoch1_boundary(bridge):
    """Four genuine complete reports; no dataset scan or model loading here."""
    marker = CAMPAIGN / 'results/epoch1/COMPLETE'
    require(marker.exists(), 'All four epoch1 reports must seal before handover')
    bridge.original.sealed(marker.parent); value = read(marker)
    require(value.get('epoch') == 1 and set(value['arm_report_seals']) == set(ARMS), 'Epoch1 global boundary differs')
    receipts = {}; identities = []
    for arm in ARMS:
        report = CAMPAIGN / 'runs' / arm / 'reports/epoch1'
        require(sha(report / 'COMPLETE') == value['arm_report_seals'][arm], 'Arm epoch1 seal differs')
        bridge.original.sealed(report)
        seal = read(report / 'COMPLETE'); payload = read(report / 'comparison.json')
        require(seal['arm'] == arm and seal['epoch'] == 1 and payload['n_inference_stages'] == 14, 'Incomplete/wrong arm coverage')
        for path, pin in seal['natural_exit_receipts_sha256'].items():
            require(sha(path) == pin, 'Bound stage receipt differs'); bridge.original.natural_exit(path); receipts[path] = pin
    # Include all actual attempts from this allocation, including smoke and CPU
    # producers. Historical6/7 training receipts remain valid but are not falsely
    # treated as this local4/5 allocation's processes.
    acquisition = datetime.fromisoformat(read(NODE / 'REQUEST.json')['eligibility_at'])
    for target in sorted((CAMPAIGN / 'queue/stages').glob('*/attempt_*/TARGET_STARTED.json')):
        record = read(target)
        if datetime.fromisoformat(record['at']) < acquisition: continue
        exit_path = target.parent / 'EXIT.json'
        bridge.original.natural_exit(exit_path)
        require(identity_key(read(exit_path)['target']) == identity_key(record), 'Stage target identity differs from its natural exit')
        receipts[str(exit_path)] = sha(exit_path); identities.append(record)
        wrapper = target.parent / 'WRAPPER_STARTED.json'
        if wrapper.exists():
            record_wrapper = read(wrapper)
            require(identity_key(record['wrapper']) == identity_key(record_wrapper), 'Stage wrapper identity differs')
            identities.append(record_wrapper)
    require(identities, 'No current allocation stage identities were found')
    return {'path': str(marker), 'sha256': sha(marker), 'stage_receipts': receipts, 'stage_identities': identities}


def validate_tree(path, allocation_id, context, required, auto, expected_source=None):
    value = read(path)
    require(value.get('schema') == TREE_SCHEMA and value.get('status') == 'PASS_OWNED_TREE_TERMINAL'
        and value.get('allocation_id') == allocation_id and value.get('fixture_only') is False
        and value.get('root_verified') is True and value.get('all_owned_descendants_enumerated') is True
        and value.get('supervisor_and_ranks_exited') is True, 'Full owned-tree terminal certification required')
    require(value['hostname'] == context['hostname'] and value['boot_id'] == context['boot_id'], 'Tree certification host/boot differs')
    if expected_source is not None: require(value.get('source_sha256') == expected_source, 'Tree producer source identity differs')
    records = value['processes']; require(records and len({identity_key(r) for r in records}) == len(records), 'Missing/duplicate process identities')
    require({identity_key(r) for r in required} <= {identity_key(r) for r in records}, 'Owned-tree certification omitted a known producer/observer')
    for identity in records:
        require(auto.process_state(identity) in ('EXITED', 'EXITED_IDENTITY_CHANGED'), 'Owned process remains active or UNKNOWN')
    for file, pin in value['files_sha256'].items(): require(sha(file) == pin, 'Tree evidence differs')
    return value


def validate(path, mode, auto, bridge, candidate_sha, source_pins):
    claim = read(path)
    require(claim.get('schema') == SCHEMA and claim.get('acquisition_kind') == 'continuous_owned_allocation'
        and claim.get('allocation_id') == ALLOCATION_ID and claim.get('node') == 'local'
        and claim.get('real_idle_claim') is False and claim.get('fixture_only') is False,
        'A real same-allocation handover is required, not a new/fabricated idle window')
    require(claim['candidate_source_sha256'] == candidate_sha and claim['mode'] == mode
        and set(claim['source_sha256']) == set(source_pins)
        and all(claim['source_sha256'][key] == pin and sha(file) == pin for key, (file, pin) in source_pins.items()), 'Own-handover source/mode proof differs')
    origin, context = initial_allocation(auto)
    require(claim['gpus'] == origin['gpus'] and claim['origin_611_claim_sha256'] == INITIAL_PINS['REQUEST.json'], 'Historical rows/UUIDs must remain unchanged')
    boundary = epoch1_boundary(bridge)
    require(claim['global_epoch1_seal_sha256'] == boundary['sha256'], 'Wrong complete epoch1 boundary')
    migration_path = SESSION / 'MIGRATION_REQUIRED_no_rhfc_epoch2.json'
    migration = read(migration_path)
    require(migration['status'] == 'TRANSPORT_TRAINING_MIGRATION_REQUIRED' and migration['implemented'] is False
        and migration['arm'] == 'no_rhfc' and migration['requested_epoch'] == 2
        and migration['saved_physical_gpus'] == [6, 7] and migration['actual_devices'] == [4, 5], 'Not the expected noRHFC epoch2 transport boundary')
    terminal = read(NODE / 'EXIT.json'); controller = read(NODE / 'TARGET_STARTED.json')
    require(terminal.get('natural_exit') is True and terminal.get('returncode') != 0
        and terminal.get('classification') == 'HARD_FAILURE' and 'TrainingTransportMigrationRequired' in terminal.get('error', ''), 'Controller must naturally exit at the expected transport-only boundary')
    transport_failed = Path(terminal['transport_terminal'])
    require(sha(transport_failed) == terminal['transport_terminal_sha256'] and 'TrainingTransportMigrationRequired' in read(transport_failed)['error'], 'Natural controller exit lineage differs')
    observer = read(OBSERVER)
    require(observer['pid'] == 3333633 and observer['start_ticks'] == 94034359
        and observer['config']['auto_source_sha256'] == origin['auto_source_sha256'], 'Must quiesce the actual recovered observer, not only old167683')
    required = boundary['stage_identities'] + [observer, controller, read(NODE / 'WRAPPER_STARTED.json')]
    tree_path = ref(claim['owned_tree_terminal']); tree = validate_tree(tree_path, ALLOCATION_ID, context, required, auto, origin['transport_source_sha256'])
    require(str(migration_path) in tree['files_sha256'] and str(NODE / 'EXIT.json') in tree['files_sha256']
        and str(OBSERVER) in tree['files_sha256'] and str(transport_failed) in tree['files_sha256'], 'Tree certificate must bind migration/controller/observer receipts')
    handoff_path = ref(claim['exclusive_handoff']); handoff = read(handoff_path)
    require(handoff.get('status') == 'PASS_CONTINUOUS_OWN_ALLOCATION_HANDOVER'
        and handoff.get('allocation_id') == ALLOCATION_ID and handoff.get('allocation_not_released') is True
        and handoff.get('V2_consumer_suspended') is True and handoff.get('fixture_only') is False
        and handoff.get('candidate_source_sha256') == candidate_sha and handoff.get('mode') == mode,
        'Root must explicitly transfer this still-owned allocation to this diagnostic')
    require(handoff['original_claim_sha256'] == INITIAL_PINS['REQUEST.json']
        and handoff['global_epoch1_seal_sha256'] == boundary['sha256']
        and handoff['owned_tree_terminal_sha256'] == sha(tree_path)
        and handoff['rank_to_UUID'] == BINDINGS and handoff['hostname'] == context['hostname']
        and handoff['boot_id'] == context['boot_id'], 'Own-handover certificate lineage differs')
    fresh(handoff['at'])
    claim['validated_allocation_id'] = ALLOCATION_ID
    return claim, origin['node_readiness'], context
