"""CPU-only tests. Real sealed2590 is an input, never a new paper result."""
import copy
import importlib.util
import os
from pathlib import Path
import sys
import tempfile
import threading
import types
import unittest
from unittest.mock import patch

PATH = Path(__file__).with_name('production.py')
spec = importlib.util.spec_from_file_location('tested_production_candidate', PATH)
m = importlib.util.module_from_spec(spec); sys.modules[spec.name] = m; spec.loader.exec_module(m)

class ProductionCandidateCPUTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
        cls.temp = tempfile.TemporaryDirectory(prefix='CPU_ONLY_', dir=PATH.parent)
        cls.root = Path(cls.temp.name)
        cls.registry = cls.root / 'UNREGISTERED_CPU_FIXTURE.json'
        m.atomic(cls.registry, {'fixture_only': True, 'root_approved': False})
        cls.plan = m.build_plan(cls.root / 'actual_train')
        cls.current = m.expected_config(cls.plan, cls.registry)
        cls.origin = m.read(m.ORIGIN / 'run_config.json')
        cls.origin_tree = m.load('prototype').tree_manifest(m.ORIGIN)
        cls.adoption = m.bootstrap_adopted(cls.plan, cls.current)
        cls.adopted = Path(cls.plan['target']['out']) / 'checkpoints' / m.ORIGIN.name
        cls.observations = {'status': 'CPU_ONLY_TEST_OBSERVATIONS_NOT_GPU_OR_PRODUCTION',
            'candidate_source_sha256': m.sha(PATH), 'origin_complete_sha256': m.ORIGIN_SEAL,
            'not_training_or_paper_results': True, 'GPU_queries': 0, 'temporary_copy_removed': True}

    @classmethod
    def tearDownClass(cls):
        if m.load('prototype').tree_manifest(m.ORIGIN) != cls.origin_tree:
            raise AssertionError('Original checkpoint bytes or links changed')
        cls.observations['CUDA_initialized'] = m.trainer().torch.cuda.is_initialized()
        m.atomic(PATH.parent / 'CPU_OBSERVATIONS.json', cls.observations)
        cls.temp.cleanup()

    def test_three_operational_fields_only(self):
        changed = {k for k in self.origin.keys() | self.current.keys() if self.origin.get(k) != self.current.get(k)}
        self.assertEqual(changed, set(m.ALLOWED))
        self.assertEqual(m.projection(self.current), m.projection(self.origin))
        self.assertEqual(self.current['epochs'], 4)
        m.trainer().verify_run_identity(self.current)
        self.assertFalse(m.trainer().torch.cuda.is_initialized())

    def test_exact_comparison_and_reject_scientific_changes(self):
        compare = m.Comparison(self.plan, self.current)
        compare(self.origin, self.current); compare(self.current, self.current)
        for key, value in [('lr', 1e-3), ('world_size', 4), ('seed', 0), ('epochs', 2), ('physical_gpus', [0, 1])]:
            alien = copy.deepcopy(self.origin); alien[key] = value
            with self.assertRaises(ValueError): compare(alien, self.current)
        mutated = copy.deepcopy(self.current); mutated['lr'] = 1e-3
        with self.assertRaises(ValueError): m.Comparison(self.plan, mutated)

    def test_full_real_checkpoint_copy_and_original_alias_validator(self):
        cpu = m.load('prototype')
        self.assertEqual(cpu.tree_manifest(self.adopted), self.origin_tree)
        self.assertTrue((self.adopted / 'training_state').is_symlink())
        self.assertEqual(m.sha(self.adopted / 'COMPLETE'), m.ORIGIN_SEAL)
        alias = self.root / 'WHOLE_TREE_ALIAS_TO_HISTORICAL_INPUT'
        alias.symlink_to(self.adopted, target_is_directory=True)
        proof = m.trainer().validate_checkpoint(alias, epoch=1, require_production=True)
        self.assertEqual(proof['path'], str(self.adopted.resolve()))
        with m.comparison_driver(self.plan, self.current):
            proof = m.trainer().validate_checkpoint(alias, self.current, epoch=1, require_production=False)
        self.assertEqual(proof['progress']['update'], 2590)
        self.observations['original_validator_accepts_whole_directory_alias_to_original_input'] = True

    def test_real_optimizer_scheduler_rng_cursor_preserved(self):
        training = m.trainer(); state = training.torch.load(self.adopted / 'trainer_state.pt', map_location='cpu', weights_only=False)
        self.assertEqual(state['progress'], self.plan['origin']['progress'])
        self.assertEqual(state['progress']['next_batch'], 0)
        self.assertEqual(state['progress']['epoch'], 1)
        self.assertEqual(len(state['rng_by_rank']), 2)
        self.assertEqual(len(state['optimizer']['state']), 372)
        self.assertEqual(state['scheduler']['last_epoch'], 2590)
        original = training.torch.load(m.ORIGIN / 'trainer_state.pt', map_location='cpu', weights_only=False)
        for name in ('optimizer', 'scheduler', 'progress', 'rng_by_rank'):
            self.assertEqual(training.state_digest(state[name]), training.state_digest(original[name]))
        # The exact original iterator is resumed at epoch2/batch0, same rank strides.
        first = next(training.global_batches(list(range(training.N_TRAIN)), 48, state['progress']['next_batch']))
        self.assertEqual(first[0], 0)
        self.assertEqual(training.batch_partition(first[1], 0, 2), list(range(0, 48, 2)))
        self.assertEqual(training.batch_partition(first[1], 1, 2), list(range(1, 48, 2)))
        self.observations['real2590_state_digests'] = {k: training.state_digest(state[k]) for k in ('optimizer', 'scheduler', 'progress', 'rng_by_rank')}
        self.observations['real_cursor'] = state['progress']

    def test_epoch_control_is_original_runtime_flag(self):
        for epoch in (2, 3, 4):
            args = m.trainer().parse_args(m.training_argv(self.plan, epoch))
            self.assertEqual(args.epochs, 4); self.assertEqual(args.stop_after_epoch, epoch)
            self.assertEqual(args.stop_after_updates, 0)
            self.assertTrue(args.resume.endswith(f'step_{2590 * (epoch - 1):08d}'))
        with self.assertRaises(ValueError): m.training_argv(self.plan, 1)

    def test_numerical_function_identities_unchanged(self):
        training = m.trainer()
        functions = {k: getattr(training, k) for k in ('main', 'save_checkpoint', 'scheduler_for', 'batch_partition', 'capture_rng', 'restore_rng', 'paired_policy_reference_logits', 'sample_weights_from_labels')}
        parent = training.parent
        with m.comparison_driver(self.plan, self.current):
            for name, value in functions.items(): self.assertIs(getattr(training, name), value)
            for name in ('objective_loss', 'load_fixed_reference', 'verify_loaded_adapter', 'aligned_tiger_scores'):
                self.assertIs(getattr(training.parent, name), getattr(parent, name))
        self.assertIs(training.parent, parent)

    def test_no_registry_or_cpu_fixture_can_unlock_production(self):
        with self.assertRaises((ValueError, FileNotFoundError)): m.gates().validate_registered_diagnostics(self.plan, self.root / 'MISSING.json')
        with self.assertRaises(ValueError): m.gates().validate_registered_diagnostics(self.plan, self.registry)
        with self.assertRaises((ValueError, FileNotFoundError)):
            m.rank_main(self.root / 'MISSING_PLAN', self.registry, self.root / 'MISSING_ADMISSION', 2)
        self.assertFalse(m.trainer().torch.cuda.is_initialized())

    def test_no_overwrite_or_diagnostic_origin(self):
        with self.assertRaises(ValueError): m.bootstrap_adopted(self.plan, self.current)
        alien = copy.deepcopy(self.plan); alien['origin']['checkpoint'] = str(m.CAMPAIGN / 'runs/no_rhfc/smoke/checkpoints/step_00000004')
        with self.assertRaises(ValueError): m.validate_plan(alien)

    def test_original_admit_seals_final_request_and_cross_epoch_entries_reject(self):
        # Real original admission code and parser; only the two hardware-query
        # subprocess results are CPU fixtures. No CUDA/NVML command is run.
        transport = m.load('transport_executor'); attempt = self.root / 'CPU_ORIGINAL_ADMIT'
        attempt.mkdir(); admission_path = self.root / 'CPU_ADMISSION.json'
        plan_path = self.root / 'CPU_PLAN.json'; m.atomic(plan_path, self.plan)
        command = m.rank_command(plan_path, self.registry, admission_path, 2)
        request = {'command': command, 'command_sha256': m.fingerprint(command),
            'stage_identity': {'arm': 'no_rhfc', 'epoch': 2, 'kind': 'production_training'},
            'environment_override': {'CUDA_VISIBLE_DEVICES': '4,5'}}
        m.atomic(attempt / 'REQUEST.json', request)
        controller = types.SimpleNamespace(stop=threading.Event(), actual_devices=[4, 5], transport_sha='CPU_ONLY',
            transport={'transport_source_sha256': m.PINS['transport_executor'][1], 'original_config_sha256': 'CPU_ONLY',
                'host': self.plan['static_identity']['hostname'], 'actual_bindings': m.BINDINGS,
                'public_environment_override': {}, 'graphics_allowlist': []})
        handler = m.ProductionContinuation.__new__(m.ProductionContinuation)
        handler.active = (2, admission_path); handler.plan = self.plan; handler.plan_path = plan_path
        handler.registry = self.registry; handler.binding = self.root / 'CPU_BINDING.json'
        m.atomic(handler.binding, {'controller_started': {'path': 'CPU_ONLY', 'sha256': 'CPU_ONLY'},
            'origin_allocation_request': {'path': 'CPU_ONLY', 'sha256': 'CPU_ONLY'},
            'root_handover': {'path': 'CPU_ONLY', 'sha256': 'CPU_ONLY'}, 'controller_identity': {}, 'shared_locks': []})
        handler.original_admit = types.MethodType(transport.TransportController.admit, controller)
        xml = '<nvidia_smi_log>' + ''.join('<gpu><uuid>' + row['uuid'] + '</uuid><fb_memory_usage><used>0 MiB</used></fb_memory_usage><processes/></gpu>' for row in m.BINDINGS) + '</nvidia_smi_log>'
        query = types.SimpleNamespace(returncode=0, stdout=xml, stderr='')
        identity_query = types.SimpleNamespace(returncode=0, stdout='{"status":"PASS"}', stderr='')
        fake_gate = types.SimpleNamespace(validate_dynamic_admission=lambda *args: {'status': 'CPU_PARSER_ONLY'})
        with patch.object(m.subprocess, 'run', side_effect=[query, identity_query]) as queries, patch.object(m, 'gates', return_value=fake_gate):
            handler.admit((4, 5), attempt)
        self.assertEqual(queries.call_count, 2)
        final_sha = m.sha(attempt / 'REQUEST.json'); admission = m.read(admission_path)
        self.assertEqual(m.read(attempt / 'TRANSPORT_BINDING.json')['request_sha256'], final_sha)
        self.assertEqual(admission['request']['sha256'], final_sha)
        self.assertEqual(m.read(attempt / 'REQUEST.json')['environment_override']['CUDA_DEVICE_ORDER'], 'PCI_BUS_ID')
        gate = m.gates()
        self.assertEqual(gate.validate_launch_request(self.plan, self.registry, admission_path, expected_epoch=2)['epoch'], 2)
        # Even within the same admission timestamp, rank and publisher cannot
        # consume epoch2 evidence for epoch3. Rejection precedes CUDA/model work.
        rank_gate = types.SimpleNamespace(validate_registered_diagnostics=lambda *args: {},
            validate_dynamic_admission=lambda *args: {}, validate_launch_request=gate.validate_launch_request)
        with patch.object(m, 'gates', return_value=rank_gate), self.assertRaisesRegex(ValueError, 'epoch'):
            m.rank_main(plan_path, self.registry, admission_path, 3)
        with self.assertRaisesRegex(ValueError, 'epoch'):
            m.publish_endpoint(self.plan, self.registry, self.root / 'UNUSED', 3, attempt / 'MISSING_EXIT.json', admission_path)
        self.observations['original_admit_final_request_sha256_consistent'] = True
        self.observations['cross_epoch_rank_and_publication_rejected_before_model_or_CUDA'] = True

if __name__ == '__main__': unittest.main(verbosity=2)
