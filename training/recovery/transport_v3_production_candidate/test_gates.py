"""Synthetic CPU parser regressions, never real diagnostic/registration evidence."""
import copy
from datetime import datetime, timedelta, timezone
import importlib.util
import json
import os
import fcntl
import socket
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('candidate_gates', Path(__file__).with_name('gates.py'))
g = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g)


class GatesTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='continuation-gate-unit-')
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.clock = datetime.now(timezone.utc)
        self.stamp = self.clock.isoformat()
        self.rows = [{'index': 4, 'uuid': 'GPU-a'}, {'index': 5, 'uuid': 'GPU-b'}]
        self.source = self.root / 'source.py'
        self.source.write_text('# synthetic source, NOT REAL GPU EVIDENCE\n')
        pins = {name: self.ref(self.source) for name in ('driver', 'prototype', 'trainer', 'transport_executor', 'owned_diagnostic', 'uuid_guard')}
        pins['gates'] = self.ref(Path(g.__file__))
        recovery = Path(g.__file__).parent.parent
        for name, path in {'prototype': recovery / 'transport_v3_prepare/transport_resume_driver.py',
                           'trainer': g.CAMPAIGN / 'project/scripts/train_decider_component_ablation.py',
                           'transport_executor': recovery / 'transport_executor.py',
                           'uuid_guard': recovery / 'probe_cuda_uuid.py'}.items():
            pins[name] = self.ref(path)
        self.identity = {'hostname': 'unit-fixture', 'boot_id': 'unit-fixture-boot',
                         'world_size': 2, 'global_batch': 48, 'packages': {'unit': '0'},
                         'original_source_sha256': {'unit': '0'}}
        origin = g.ORIGINS['restore2590-only']
        self.plan = {'schema': g.PLAN_SCHEMA, 'production_origin_only': True,
            'origin': {'checkpoint': origin['path'], 'checkpoint_complete_sha256': origin['complete_sha256'],
                       'config_sha256': origin['config_sha256'], 'trainer_state_sha256': 'state', 'adapter_sha256': 'adapter'},
            'target': {'physical_gpus': [4, 5], 'rank_to_UUID': self.rows, 'allocation_id': 'unit-allocation',
                       'origin_611_claim_sha256': 'request'},
            'static_identity': self.identity, 'source_pins': pins}
        self.global_seal = self.write('global.json', {'status': 'PASS', 'epoch': 1,
            'arm_report_seals': {key: 'unit' for key in ('no_rhfc', 'no_tiger_soft_prior', 'no_extra_kl', 'injected_weight_1')}})
        self.registry_path = self.root / 'registry.json'
        self.registry = {'schema': g.REGISTRY_SCHEMA, 'status': 'PASS_ROOT_REGISTERED_REAL_GPU_DIAGNOSTICS',
            'root_approved': True, 'fixture_only': False,
            'plan_content_sha256': g.content_sha256(self.plan), 'approved_source_pins': pins,
            'target': self.plan['target'], 'production_origin': self.plan['origin'],
            'static_identity': self.identity, 'global_epoch1_seal': self.ref(self.global_seal), 'diagnostics': {}}
        for mode in g.ORIGINS:
            self.make_diagnostic(mode)
        self.save_registry()

    def write(self, path, value):
        path = Path(path)
        if not path.is_absolute():
            path = self.root / path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value, sort_keys=True))
        return path

    def ref(self, path):
        return {'path': str(path), 'sha256': g.sha256(path)}

    def save_registry(self):
        self.write(self.registry_path, self.registry)

    def make_diagnostic(self, mode):
        out = self.root / mode
        index = {}
        for name in ('LAUNCH_SPEC.json', 'run_config.json', 'REQUEST.json', 'BINDING.json', 'NVML.json', 'UUID.stdout.json'):
            index[name] = g.sha256(self.write(out / name, {'synthetic_unit_only': True}))
        raw = out / 'NVML.raw.xml'; raw.write_text('<unit/>'); index[raw.name] = g.sha256(raw)
        source = out / 'DIAGNOSTIC_SOURCE.py'; source.write_bytes(self.source.read_bytes()); index[source.name] = g.sha256(source)
        index['EXIT.json'] = g.sha256(self.write(out / 'EXIT.json', {'natural_exit': True, 'returncode': 0, 'at': self.stamp}))
        for rank in range(2):
            report = {'status': 'PASS_REAL_GPU_DIAGNOSTIC_RETURN', 'mode': mode, 'rank': rank,
                'candidate_source_sha256': g.sha256(self.source), 'actual_CVD': '4,5',
                'restored_input_rank_rng_sha256': 'rng', 'expected_input_rank_rng_sha256': 'rng',
                'producer_identity': {'pid': rank + 1, 'start_ticks': 1},
                'progress': {'update': 6 if mode == 'smoke4-to6' else 2590}}
            name = f'DIAGNOSTIC_RANK{rank}.json'; index[name] = g.sha256(self.write(out / name, report))
            name = f'RANK_EXIT{rank}.json'; index[name] = g.sha256(self.write(out / name, {'status': 'PASS_NATURAL_RETURN'}))
        origin = {**g.ORIGINS[mode], 'state_sha256': 'state', 'adapter_sha256': 'adapter'}
        complete = {'schema': g.DIAGNOSTIC_SCHEMA, 'status': 'PASS_NONPAPER_DIAGNOSTIC_ONLY',
            'mode': mode, 'production_continuation_forbidden': True,
            'source_sha256': g.sha256(self.source), 'allocation_id': 'unit-allocation',
            'origin_611_claim_sha256': 'request', 'actual_CVD': '4,5', 'rank_to_UUID': self.rows,
            'static_identity': self.identity, 'origin': origin,
            'global_epoch1_seal_sha256': g.sha256(self.global_seal), 'files_sha256': index,
            'natural_torchrun_EXIT_sha256': index['EXIT.json'],
            'rank_returns_sha256': {name: index[name] for name in ('RANK_EXIT0.json', 'RANK_EXIT1.json', 'DIAGNOSTIC_RANK0.json', 'DIAGNOSTIC_RANK1.json')}}
        cp = self.write(out / 'DIAGNOSTIC_COMPLETE.json', complete)
        terminal = {'schema': 'decider_owned_gpu_tree_terminal_v1', 'status': 'PASS_OWNED_TREE_TERMINAL',
            'allocation_id': 'unit-allocation', 'hostname': self.identity['hostname'], 'boot_id': self.identity['boot_id'],
            'source_sha256': g.sha256(self.source), 'all_owned_descendants_enumerated': True,
            'supervisor_and_ranks_exited': True, 'root_verified': True, 'fixture_only': False,
            'processes': [{'pid': 1, 'start_ticks': 1}], 'files_sha256': {str(cp): g.sha256(cp)}}
        tp = self.write(out / 'OWNED_TREE_TERMINAL.json', terminal)
        self.registry['diagnostics'][mode] = {'complete': self.ref(cp), 'owned_tree_terminal': self.ref(tp)}

    def test_structurally_complete_static_parser_and_no_arbitrary_TTL(self):
        # This does not establish real execution; it tests only the CPU parser.
        result = g.validate_registered_diagnostics(self.plan, self.registry_path)
        self.assertEqual(result['status'], 'PASS_REGISTERED_REAL_DIAGNOSTICS')
        self.assertTrue(result['static_evidence_has_no_age_TTL'])

    def test_missing_registry(self):
        with self.assertRaises(g.GateFailure):
            g.validate_registered_diagnostics(self.plan, self.root / 'absent.json')

    def test_fixture_CPU_or_unapproved_registry(self):
        for field, value in (('fixture_only', True), ('CPU_only', True), ('root_approved', False)):
            registry = copy.deepcopy(self.registry); registry[field] = value
            self.write(self.registry_path, registry)
            with self.assertRaises(g.GateFailure):
                g.validate_registered_diagnostics(self.plan, self.registry_path)

    def test_wrong_source_pin(self):
        self.plan['source_pins']['trainer']['sha256'] = 'bad'
        with self.assertRaises(g.GateFailure):
            g.validate_registered_diagnostics(self.plan, self.registry_path)

    def test_wrong_boot_or_allocation(self):
        for field in ('static_identity', 'target'):
            saved = copy.deepcopy(self.registry)
            self.registry[field] = {}
            self.save_registry()
            with self.assertRaises(g.GateFailure):
                g.validate_registered_diagnostics(self.plan, self.registry_path)
            self.registry = saved

    def test_only_original2590_initializer(self):
        self.plan['origin']['checkpoint'] = str(self.root / 'smoke4-to6/checkpoints/step_00000006')
        with self.assertRaises(g.GateFailure):
            g.validate_registered_diagnostics(self.plan, self.registry_path)

    def test_both_diagnostic_modes_required(self):
        del self.registry['diagnostics']['smoke4-to6']; self.save_registry()
        with self.assertRaises(g.GateFailure):
            g.validate_registered_diagnostics(self.plan, self.registry_path)

    def test_changed_rank_or_exit_bytes_rejected(self):
        self.write(self.root / 'smoke4-to6/EXIT.json', {'natural_exit': False, 'returncode': 0})
        with self.assertRaises(g.GateFailure):
            g.validate_registered_diagnostics(self.plan, self.registry_path)

    def test_index_cannot_escape_diagnostic_tree(self):
        path = self.root / 'smoke4-to6/DIAGNOSTIC_COMPLETE.json'
        value = json.loads(path.read_text()); value['files_sha256']['../escape'] = 'bad'
        self.write(path, value)
        self.registry['diagnostics']['smoke4-to6']['complete'] = self.ref(path); self.save_registry()
        with self.assertRaises(g.GateFailure):
            g.validate_registered_diagnostics(self.plan, self.registry_path)

    def test_rankreturn_cannot_substitute_tree_terminal(self):
        del self.registry['diagnostics']['restore2590-only']['owned_tree_terminal']; self.save_registry()
        with self.assertRaises(g.GateFailure):
            g.validate_registered_diagnostics(self.plan, self.registry_path)

    def test_dynamic_age_boundaries_and_future(self):
        for seconds in (0, 240):
            g._age({'at': (self.clock - timedelta(seconds=seconds)).isoformat()}, self.clock, 'test')
        for seconds in (240.01, -0.01):
            with self.assertRaises(g.GateFailure):
                g._age({'at': (self.clock - timedelta(seconds=seconds)).isoformat()}, self.clock, 'test')

    def test_dynamic_missing_admission_does_not_authorize(self):
        with self.assertRaises(g.GateFailure):
            g.validate_dynamic_admission(self.plan, self.registry_path, self.root / 'absent.json', now=self.clock)

    def test_unknown_controller_is_rejected_without_signals(self):
        with self.assertRaises(g.GateFailure):
            g._process_and_locks({'hostname': 'different-host', 'pid': -1}, [])

    def test_real_tiny_file_flock_and_pid_identity(self):
        own_campaign = self.root / 'own-lock-test'
        paths = [own_campaign / 'controller.lock', own_campaign / 'recovery_20261202/auto_handoff_v2/node_claim.lock']
        streams = []; rows = []
        try:
            for path in paths:
                path.parent.mkdir(parents=True, exist_ok=True)
                stream = path.open('w'); streams.append(stream)
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                stat = path.stat()
                rows.append({'path': str(path), 'device': stat.st_dev, 'inode': stat.st_ino, 'fd': stream.fileno()})
            fields = Path('/proc/self/stat').read_text().rsplit(')', 1)[1].split()
            identity = {'hostname': socket.gethostname(), 'pid': os.getpid(), 'uid': os.getuid(),
                        'start_ticks': int(fields[19]), 'boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip()}
            with patch.object(g, 'CAMPAIGN', own_campaign):
                g._process_and_locks(identity, rows)
                fcntl.flock(streams[0].fileno(), fcntl.LOCK_UN)
                with self.assertRaises(g.GateFailure):
                    g._process_and_locks(identity, rows)
        finally:
            for stream in streams:
                stream.close()

    def test_resealed_nonnatural_exit_still_rejected(self):
        out = self.root / 'smoke4-to6'
        self.write(out / 'EXIT.json', {'natural_exit': False, 'returncode': 0})
        cp = out / 'DIAGNOSTIC_COMPLETE.json'
        complete = json.loads(cp.read_text())
        complete['files_sha256']['EXIT.json'] = g.sha256(out / 'EXIT.json')
        complete['natural_torchrun_EXIT_sha256'] = complete['files_sha256']['EXIT.json']
        self.write(cp, complete)
        tp = out / 'OWNED_TREE_TERMINAL.json'; terminal = json.loads(tp.read_text())
        terminal['files_sha256'][str(cp)] = g.sha256(cp); self.write(tp, terminal)
        self.registry['diagnostics']['smoke4-to6'] = {'complete': self.ref(cp), 'owned_tree_terminal': self.ref(tp)}
        self.save_registry()
        with self.assertRaises(g.GateFailure):
            g.validate_registered_diagnostics(self.plan, self.registry_path)

    def make_admission(self):
        origin_request = self.write('original-request.json', {'unit_original_allocation': True})
        self.plan['target']['origin_611_claim_sha256'] = g.sha256(origin_request)
        self.registry['target'] = self.plan['target']
        self.registry['plan_content_sha256'] = g.content_sha256(self.plan)
        for mode in g.ORIGINS:
            cp = self.root / mode / 'DIAGNOSTIC_COMPLETE.json'
            complete = json.loads(cp.read_text()); complete['origin_611_claim_sha256'] = g.sha256(origin_request)
            self.write(cp, complete)
            tp = self.root / mode / 'OWNED_TREE_TERMINAL.json'
            terminal = json.loads(tp.read_text()); terminal['files_sha256'][str(cp)] = g.sha256(cp); self.write(tp, terminal)
            self.registry['diagnostics'][mode] = {'complete': self.ref(cp), 'owned_tree_terminal': self.ref(tp)}
        self.save_registry()
        identity = {'hostname': self.identity['hostname'], 'boot_id': self.identity['boot_id'],
                    'pid': 1234, 'uid': 1234, 'start_ticks': 1234}
        lineage = {'allocation_id': self.plan['target']['allocation_id'],
                   'plan_content_sha256': g.content_sha256(self.plan), 'registry_sha256': g.sha256(self.registry_path)}
        # Old but valid persistent handover: fresh relative to initial bind only.
        old = (self.clock - timedelta(days=10)).isoformat()
        handover = self.write('handover.json', {**lineage, 'status': 'PASS_OWNED_PRODUCTION_HANDOVER',
                                              'root_approved': True, 'at': old})
        started = self.write('started.json', {**lineage, 'status': 'PASS_OWNED_PRODUCTION_CONTROLLER_BINDING',
            'at': old, 'root_handover_sha256': g.sha256(handover), 'controller_identity': identity, 'shared_locks': []})
        plan_file = self.write('current-plan.json', self.plan)
        admission_path = self.root / 'admission.json'
        command = ['/data2/lyq/laya_usersim/laya_usersim/.venv-decider/bin/python', '-m', 'torch.distributed.run',
            '--standalone', '--nnodes=1', '--nproc-per-node=2', self.plan['source_pins']['driver']['path'],
            'rank', '--plan', str(plan_file), '--registry', str(self.registry_path),
            '--admission', str(admission_path), '--epoch', '2']
        stage = {'arm': 'no_rhfc', 'epoch': 2, 'kind': 'production_training'}
        environment = {'CUDA_VISIBLE_DEVICES': '4,5', 'CUDA_DEVICE_ORDER': 'PCI_BUS_ID'}
        launch = {'command': command, 'command_sha256': g.content_sha256(command), 'environment_override': environment}
        request = self.write('current-request.json', {**launch, 'stage_identity': stage})
        transport = self.write('current-transport-binding.json', {'request_sha256': g.sha256(request),
            'actual_devices': [4, 5], 'actual_bindings': self.rows,
            'transport_source_sha256': self.plan['source_pins']['transport_executor']['sha256']})
        raw = self.root / 'current-nvml.xml'; raw.write_text('<unit-synthetic-only/>')
        nvml = self.write('current-nvml.json', {'status': 'PASS', 'at': self.stamp,
            'actual_requested_devices': [4, 5], 'devices': {str(row['index']): {'UUID': row['uuid']} for row in self.rows},
            'raw_xml_sha256': g.sha256(raw), 'one_shot_only': True})
        uuid = self.write('current-uuid.json', {'status': 'PASS', 'at': self.stamp,
            'source_sha256': self.plan['source_pins']['uuid_guard']['sha256'],
            'hostname': self.identity['hostname'], 'boot_id': self.identity['boot_id'],
            'visible_device_count': 2, 'environment': {'CUDA_VISIBLE_DEVICES': '4,5', 'CUDA_DEVICE_ORDER': 'PCI_BUS_ID'},
            'CUDA_context_created': False, 'environment_modified': False,
            'API_calls': [{'api': 'cuInit', 'return_code': 0}],
            'bindings': [{'rank': rank, 'nvml_index': row['index'], 'expected_uuid': row['uuid'], 'actual_uuid': row['uuid']}
                         for rank, row in enumerate(self.rows)]})
        admission = {**lineage, 'schema': g.DYNAMIC_SCHEMA, 'status': 'PASS_REAL_PRODUCTION_ADMISSION',
            'fixture_only': False, 'at': self.stamp, 'rank_to_UUID': self.rows, 'epoch': 2, 'actual_CVD': '4,5',
            'stage_identity': stage, 'launch': launch, 'plan_file': self.ref(plan_file), 'transport_binding': self.ref(transport),
            'request': self.ref(request), 'origin_allocation_request': self.ref(origin_request),
            'root_handover': self.ref(handover), 'controller_started': self.ref(started),
            'controller_identity': identity, 'shared_locks': [], 'locks_held': True,
            'nvml': self.ref(nvml), 'nvml_raw': self.ref(raw), 'uuid': self.ref(uuid)}
        return self.write('admission.json', admission), admission

    def test_current_admission_cannot_be_reused_for_other_epoch(self):
        path, _ = self.make_admission()
        result = g.validate_launch_request(self.plan, self.registry_path, path, expected_epoch=2)
        self.assertEqual(result['epoch'], 2)
        with self.assertRaises(g.GateFailure):
            g.validate_launch_request(self.plan, self.registry_path, path, expected_epoch=3)

    def test_other_argv_or_environment_rejected_even_after_rehash(self):
        path, original = self.make_admission()
        for mutation in ('command', 'CUDA_VISIBLE_DEVICES', 'CUDA_DEVICE_ORDER', 'stage_identity'):
            document = copy.deepcopy(original)
            request_path = Path(document['request']['path']); request = json.loads(request_path.read_text())
            request.update(copy.deepcopy(original['launch']), stage_identity=copy.deepcopy(original['stage_identity']))
            if mutation == 'command': request['command'][-1] = '3'; request['command_sha256'] = g.content_sha256(request['command'])
            elif mutation == 'stage_identity': request['stage_identity']['arm'] = 'no_extra_kl'
            else: request['environment_override'][mutation] = '0,1' if mutation == 'CUDA_VISIBLE_DEVICES' else 'FASTEST_FIRST'
            self.write(request_path, request); document['request'] = self.ref(request_path)
            document['launch'] = {key: request[key] for key in ('command', 'command_sha256', 'environment_override')}
            document['stage_identity'] = request['stage_identity']
            transport_path = Path(document['transport_binding']['path']); transport = json.loads(transport_path.read_text())
            transport['request_sha256'] = g.sha256(request_path); self.write(transport_path, transport)
            document['transport_binding'] = self.ref(transport_path); self.write(path, document)
            with self.assertRaises(g.GateFailure): g.validate_launch_request(self.plan, self.registry_path, path, expected_epoch=2)

    def test_request_mutation_after_transport_seal_rejected(self):
        path, document = self.make_admission()
        request_path = Path(document['request']['path']); request = json.loads(request_path.read_text())
        request['environment_override']['ANOTHER_PUBLIC_FLAG'] = 'changed-after-seal'
        self.write(request_path, request); document['request'] = self.ref(request_path)
        document['launch']['environment_override'] = request['environment_override']; self.write(path, document)
        with self.assertRaises(g.GateFailure): g.validate_launch_request(self.plan, self.registry_path, path, expected_epoch=2)

    def test_dynamic_fresh_proofs_and_old_continuous_binding_parser(self):
        path, admission = self.make_admission()
        with patch.object(g, '_process_and_locks') as proc:
            result = g.validate_dynamic_admission(self.plan, self.registry_path, path, now=self.clock)
            proc.assert_called_once()
            self.assertEqual(result['status'], 'PASS_REAL_DYNAMIC_PRODUCTION_ADMISSION')

    def test_dynamic_stale_gpu_proof_or_changed_controller_rejected(self):
        path, admission = self.make_admission()
        for mutate in ('at', 'controller_identity'):
            value = copy.deepcopy(admission)
            if mutate == 'at': value['at'] = (self.clock - timedelta(seconds=241)).isoformat()
            else: value['controller_identity']['start_ticks'] += 1
            self.write(path, value)
            with patch.object(g, '_process_and_locks'), self.assertRaises(g.GateFailure):
                g.validate_dynamic_admission(self.plan, self.registry_path, path, now=self.clock)


if __name__ == '__main__':
    unittest.main()
