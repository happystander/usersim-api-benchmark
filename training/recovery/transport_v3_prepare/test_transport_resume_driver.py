"""CPU fixtures only; no GPU allocation, CUDA RNG restore, model load or SSH."""
import copy
import importlib.util
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

PATH = Path(__file__).with_name('transport_resume_driver.py')
spec = importlib.util.spec_from_file_location('tested_transport_v3_driver', PATH)
m = importlib.util.module_from_spec(spec); sys.modules[spec.name] = m; spec.loader.exec_module(m)
ORIGIN = m.CAMPAIGN / 'runs/no_rhfc/train/checkpoints/step_00002590'


class RealOriginCPUPrototypeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
        cls.temp = tempfile.TemporaryDirectory(prefix='CPU_ONLY_', dir=PATH.parent)
        cls.root = Path(cls.temp.name); cls.trainer = m.load_trainer()
        cls.origin_manifest = m.tree_manifest(ORIGIN)
        cls.plan = m.build_cpu_fixture_plan(ORIGIN, cls.root / 'continuation', [
            {'index': 0, 'uuid': 'GPU-00000000-0000-0000-0000-000000000000'},
            {'index': 1, 'uuid': 'GPU-00000000-0000-0000-0000-000000000001'}])
        cls.current = m.prepare_fixture_config(cls.plan)
        cls.origin = m.read(ORIGIN / 'run_config.json')
        cls.evidence = {'status': 'CPU_OBSERVATIONS_REQUIRE_PASSING_TEST_LOG', 'driver_source_sha256': m.sha(PATH),
            'origin_checkpoint': str(ORIGIN), 'origin_complete_sha256': m.sha(ORIGIN / 'COMPLETE'),
            'fixture_plan': cls.plan, 'fixture_config': cls.current,
            'production_or_paper_result': False, 'temporary_adopted_copy_removed_after_tests': True}

    @classmethod
    def tearDownClass(cls):
        if m.tree_manifest(ORIGIN) != cls.origin_manifest: raise AssertionError('Immutable origin checkpoint changed')
        m.atomic(m.HERE / 'CPU_OBSERVATIONS.json', cls.evidence)
        cls.temp.cleanup()

    def test_a_operational_diff_is_exactly_three_keys(self):
        changed = {key for key in self.origin.keys() | self.current.keys() if self.origin.get(key) != self.current.get(key)}
        self.assertEqual(changed, set(m.ALLOWED_OPERATIONAL_KEYS))
        self.assertEqual(m.scientific_projection(self.origin), m.scientific_projection(self.current))
        self.assertEqual(self.current['physical_gpus'], [0, 1])
        self.assertEqual(self.current['transport_execution']['observed_real_CUDA_VISIBLE_DEVICES'], '')
        self.assertFalse(self.current['transport_execution']['target']['binding_observed_on_hardware'])
        self.assertFalse(self.trainer.torch.cuda.is_initialized())

    def test_b_comparator_binds_exact_origin_and_exact_segment(self):
        compare = m.ContinuationComparison(self.plan, self.current)
        compare(self.origin, self.current); compare(self.current, self.current)
        alien = copy.deepcopy(self.origin); alien['physical_gpus'] = [2, 3]
        with self.assertRaises(ValueError): compare(alien, self.current)
        alien = copy.deepcopy(self.origin); alien['out'] = '/tmp/an_unbound_origin'
        with self.assertRaises(ValueError): compare(alien, self.current)

    def test_c_every_unlisted_config_change_is_rejected(self):
        compare = m.ContinuationComparison(self.plan, self.current)
        changes = {'lr': .001, 'world_size': 4, 'global_batch': 96, 'data': '/tmp/other',
            'seed': 7, 'micro_max_tokens': 65536, 'model': '/tmp/model', 'packages': {},
            'source_sha256': {}, 'curriculum_schedule': {}, 'reward_scale': .7,
            'some_extra_silent_key': True}
        for key, value in changes.items():
            current = copy.deepcopy(self.current); current[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError): compare(self.origin, current)
        metadata = copy.deepcopy(self.current); metadata['transport_execution']['driver_source_sha256'] = 'fake'
        with self.assertRaises(ValueError): compare(self.origin, metadata)

    def test_d_prepared_target_cannot_be_forged(self):
        for key, value in [('lr', .002), ('physical_gpus', [2, 3]), ('out', '/tmp/other')]:
            current = copy.deepcopy(self.current); current[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError): m.ContinuationComparison(self.plan, current)

    def test_e_only_config_proxy_and_prepare_metadata_hook_change(self):
        parent = self.trainer.parent; prepare = self.trainer.prepare
        result = m.assert_numerical_functions_unchanged(self.plan, self.current)
        self.evidence['numerical_function_identity'] = result
        self.assertEqual(result['status'], 'PASS_ORIGINAL_MAIN_AND_NUMERICAL_FUNCTION_IDENTITIES')
        self.assertIs(self.trainer.parent, parent); self.assertIs(self.trainer.prepare, prepare)
        args = m.arguments_from_origin(self.origin, self.plan['target']['out'], Path(self.plan['target']['out']) / 'checkpoints' / ORIGIN.name)
        with m.comparison_driver(self.plan, self.current):
            with patch.object(self.trainer, 'visible_device_labels', return_value=[0, 1]):
                self.assertEqual(self.trainer.prepare(args), self.current)
            with self.assertRaises(ValueError): self.trainer.prepare(args)  # Empty actual CVD is not the fixture assignment.
        self.assertIs(self.trainer.parent, parent); self.assertIs(self.trainer.prepare, prepare)

    def test_f_original_evaluation_identity_ignores_extra_metadata_so_driver_must_guard(self):
        # This is an actual original identity-validator call, not a fake seal.
        self.trainer.verify_run_identity(self.current)
        self.assertEqual(m.validate_transport_config(self.current, self.plan, require_production=False)['production_eligible'], False)
        with self.assertRaises(ValueError): m.validate_transport_config(self.current, self.plan, require_production=True)
        with patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': '5'}), \
             patch.object(self.trainer, 'prepare', side_effect=AssertionError('Evaluation must not rerun training prepare')), \
             patch.object(self.trainer, 'visible_device_labels', side_effect=AssertionError('Evaluation must not read its CVD as training topology')):
            self.assertFalse(m.validate_transport_config(self.current, self.plan, require_production=False)['production_eligible'])

    def test_f2_full_config_none_validator_accepts_extra_metadata_but_driver_rejects_fixture(self):
        # Temporary deliberately nonproduction metadata fixture. It is removed
        # within this test and never offered to any evaluator/queue as a model.
        with tempfile.TemporaryDirectory(prefix='NONPAPER_METADATA_FIXTURE_', dir=self.root) as temporary:
            checkpoint = Path(temporary) / 'fixture'
            shutil.copytree(ORIGIN, checkpoint, symlinks=True)
            m.atomic(checkpoint / 'run_config.json', self.current)
            marker = m.read(checkpoint / 'COMPLETE')
            marker['run_config_sha256'] = m.sha(checkpoint / 'run_config.json')
            marker['files_sha256']['run_config.json'] = marker['run_config_sha256']
            m.atomic(checkpoint / 'COMPLETE', marker)
            m.atomic(checkpoint / 'CPU_ONLY_NOT_A_TRAINED_MODEL.json', {'fixture_only': True, 'production_eligible': False})
            original = self.trainer.validate_checkpoint(checkpoint, config=None, require_production=True)
            self.assertEqual(original['config']['transport_execution']['CPU_fixture_only'], True)
            with self.assertRaises(ValueError): m.validate_transport_config(original['config'], self.plan, require_production=True)
            self.evidence['original_validator_extra_metadata_gap'] = {'status': 'CONFIRMED_ON_TEMPORARY_CPU_FIXTURE',
                'original_config_none_accepts_extra_metadata': True, 'lineage_driver_rejects_fixture_for_production': True,
                'temporary_fixture_destroyed': True, 'new_GPU_training_or_result': False}

    def test_g_adopted_original_bytes_pass_real_resume_validation_without_relabeling(self):
        result = m.bootstrap_fixture_root(self.plan, self.current)
        self.evidence['bootstrap'] = result
        adopted = Path(result['adopted_checkpoint'])
        self.assertEqual(m.tree_manifest(adopted), self.origin_manifest)
        self.assertEqual(m.read(adopted / 'run_config.json'), self.origin)
        self.assertEqual(m.read(Path(self.plan['target']['out']) / 'run_config.json'), self.current)
        self.assertTrue(result['adopted_input_only_not_new_model']); self.assertFalse(result['training_started'])
        self.assertEqual(result['original_cursor']['update'], 2590)
        archive = adopted.parents[1] / 'transport_provenance'
        sealed = m.read(archive / 'COMPLETE.json')
        for name, digest in sealed['files_sha256'].items(): self.assertEqual(m.sha(archive / name), digest)
        self.assertEqual((archive / 'transport_resume_driver.py').read_bytes(), PATH.read_bytes())
        self.assertEqual(m.read(archive / 'plan.json'), self.plan)
        # config=None accepts this unchanged real historical checkpoint; it is
        # not evidence that a new physical binding has trained the adapter.
        self.assertEqual(self.trainer.validate_checkpoint(adopted, require_production=True)['progress']['update'], 2590)
        self.assertEqual(m.tree_manifest(ORIGIN), self.origin_manifest)

    def test_h_real_state_adam_scheduler_rng_control(self):
        adopted = Path(self.plan['target']['out']) / 'checkpoints' / ORIGIN.name
        self.assertTrue(adopted.exists())
        result = m.audit_real_cpu_state(self.plan, self.current, adopted)
        self.evidence['real_state_restore_and_synthetic_update'] = result
        self.assertEqual(result['control_after'], result['transport_after'])
        self.assertEqual(result['progress']['questions_seen'], 124316)
        self.assertTrue(all(row['CPU_next_draws_equal'] and not row['CUDA_rng_restored'] for row in result['rank_rng']))
        self.assertFalse(result['production_or_paper_result']); self.assertFalse(result['CUDA_initialized'])

    def test_i_objective_and_gradient_match_original_function(self):
        torch = self.trainer.torch; parent = self.trainer.parent
        torch.manual_seed(123)
        values = torch.randn(3, 14); reference = torch.randn(3, 14); scores = torch.randn(3, 14)
        gold = torch.tensor([0, 1, 7]); count = torch.tensor([8, 10, 14]); weights = torch.tensor([1., .1, 1.])
        args = m.arguments_from_origin(self.origin, self.plan['target']['out'], ORIGIN)
        control = values.clone().requires_grad_(True)
        loss, stats = parent.objective_loss(control, gold, count, reference, scores, weights, 2.1, args); loss.backward()
        with m.comparison_driver(self.plan, self.current):
            actual = values.clone().requires_grad_(True)
            other, other_stats = self.trainer.parent.objective_loss(actual, gold, count, reference, scores, weights, 2.1, args)
            other.backward()
        self.assertTrue(torch.equal(loss, other)); self.assertTrue(torch.equal(control.grad, actual.grad))
        self.assertEqual(self.trainer.state_digest(stats), self.trainer.state_digest(other_stats))
        self.evidence['objective_and_gradient_control'] = {'status': 'PASS', 'exact_loss_equal': True,
            'exact_gradient_equal': True, 'exact_diagnostics_equal': True,
            'loss': float(loss.detach()), 'gradient_sha256': self.trainer.state_digest(control.grad)}

    def test_j_world_and_current_plan_identity_cannot_migrate(self):
        plan = copy.deepcopy(self.plan); plan['comparison_allowlist'].append('lr')
        with self.assertRaises(ValueError): m.validate_plan(plan)
        plan = copy.deepcopy(self.plan); plan['origin']['trainer_state_sha256'] = '0' * 64
        with self.assertRaises(ValueError): m.validate_plan(plan)
        plan = copy.deepcopy(self.plan); plan['driver_source_sha256'] = '0' * 64
        with self.assertRaises(ValueError): m.validate_plan(plan)
        plan = copy.deepcopy(self.plan); plan['target']['rank_to_UUID_fixture'].append({'index': 2, 'uuid': 'GPU-00000000-0000-0000-0000-000000000002'})
        with self.assertRaises(ValueError): m.validate_plan(plan)
        plan = copy.deepcopy(self.plan); plan['target']['silently_ignore'] = True
        with self.assertRaises(ValueError): m.validate_plan(plan)


if __name__ == '__main__': unittest.main(verbosity=2)
