"""Real canonical imports/metadata; no GPU command or model execution."""
import copy
from datetime import datetime, timedelta
import importlib.util
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

PATH = Path(__file__).with_name('diagnostic.py')
spec = importlib.util.spec_from_file_location('tested_owned_gpu_candidate', PATH)
m = importlib.util.module_from_spec(spec); sys.modules[spec.name] = m; spec.loader.exec_module(m)


class DiagnosticCPUBranchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
        cls.trainer = m.load('cpu_driver').load_trainer()
        cls.identities = {mode: m.origin_identity(mode) for mode in m.MODES}
        cls.auto = m.load('auto_v2')

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='CPU_TEST_ONLY_', dir=PATH.parent)
        self.root = Path(self.temp.name)

    def tearDown(self): self.temp.cleanup()

    def target_spec(self, mode):
        return {'schema': m.SCHEMA, 'mode': mode, 'fixture_only': True,
            'candidate_source_sha256': m.sha(PATH), 'origin': self.identities[mode],
            'out': str(self.root / mode), 'physical_gpus': [0, 1],
            'adopted': str(self.root / mode / 'checkpoints' / Path(self.identities[mode]['path']).name),
            'binding': {'status': 'CPU_TEST_FIXTURE_NOT_REAL_BINDING', 'bindings': [
                {'index': i, 'uuid': f'GPU-00000000-0000-0000-0000-{i:012d}'} for i in range(2)],
                'namespace_context': {'hostname': socket.gethostname(), 'fixture_only': True}},
            'binding_sha256': '0' * 64, 'claim_sha256': '1' * 64}

    def make_claim(self):
        ready = m.read(m.RECOVERY / 'AUTO_NODE_READINESS_V2.json')
        ready_path = self.root / 'readiness.json'; m.atomic(ready_path, ready)
        rows = [{'node': 'local', 'index': i, 'uuid': f'GPU-00000000-0000-0000-0000-{i:012d}',
            'window_id': f'CPU_TEST_WINDOW_{i}', 'last_observed_utc': m.now(), 'sampled_idle_seconds': 601,
            'idle_observations': 6, 'eligible': True, 'reasons': [], 'processes': [], 'connection': {'kind': 'local'}} for i in range(2)]
        eligibility = self.root / 'eligibility.json'; m.atomic(eligibility, {'at': m.now(), 'gpus': rows})
        handoff = self.root / 'handoff.json'
        watcher = m.RECOVERY / 'idle_watch/PROCESS.json'
        m.atomic(handoff, {'status': 'CPU_FIXTURE_HANDOFF_NOT_EXECUTABLE', 'at': m.now(),
            'V2_consumer_suspended': True, 'owned_GPU_job_active': False, 'claim_id': 'cpu_fixture',
            'registered_watcher_sha256': m.sha(watcher), 'certified_eligibility_sha256': m.sha(eligibility),
            'certified_window_ids': [row['window_id'] for row in rows], 'actual_watcher_snapshot_certified': False,
            'consumer_hostname': socket.gethostname(), 'consumer_identity': {'pid': 999999999, 'uid': os.getuid(), 'start_ticks': 1}})
        claim = {'schema': m.CLAIM_SCHEMA, 'purpose': 'two_rank_transport_diagnostic',
            'real_idle_claim': False, 'fixture_only': True, 'candidate_source_sha256': m.sha(PATH),
            'mode': 'smoke4-to6', 'node': 'local', 'claim_id': 'cpu_fixture', 'gpus': rows,
            'source_sha256': {key: pin for key, (_, pin) in m.SOURCE_PINS.items()},
            'watcher_process': {'path': str(watcher), 'sha256': m.sha(watcher)},
            'eligibility': {'path': str(eligibility), 'sha256': m.sha(eligibility)},
            'readiness': {'path': str(ready_path), 'sha256': m.sha(ready_path)},
            'exclusive_handoff': {'path': str(handoff), 'sha256': m.sha(handoff)}}
        path = self.root / 'claim.json'; m.atomic(path, claim)
        return path, claim, handoff

    def test_default_prepare_uses_real_imports_and_both_pinned_origins(self):
        with patch.object(m.subprocess, 'run', side_effect=AssertionError('Prepare must never invoke NVML/driver subprocess')):
            report = m.prepare_manifest(self.root / 'prepare')
        self.assertEqual(report['status'], 'PASS_CPU_PREPARE_ONLY'); self.assertFalse(report['CUDA_initialized'])
        self.assertFalse(report['GPU_execution_authorized_by_this_manifest'])
        self.assertEqual(set(report['branches']), set(m.MODES))

    def test_smoke_branch_keeps_real_smoke_and_exact_runtime_limit(self):
        identity = self.identities['smoke4-to6']; fixture = self.target_spec('smoke4-to6')
        args = self.trainer.parse_args(m.training_argv(identity, fixture['out'], fixture['adopted']))
        self.assertTrue(args.smoke); self.assertEqual(args.stop_after_updates, 6); self.assertEqual(args.stop_after_epoch, 0)
        with patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': '0,1'}): current = m.prepared_config(fixture, args)
        self.assertTrue(current['smoke']); self.assertFalse(current['production_result_eligible'])
        self.assertEqual(current['physical_gpus'], [0, 1]); self.assertTrue(current['transport_execution']['production_continuation_forbidden'])
        self.assertEqual({k: v for k, v in current.items() if k not in m.ALLOWED}, {k: v for k, v in identity['config'].items() if k not in m.ALLOWED})
        self.assertFalse(self.trainer.torch.cuda.is_initialized())

    def test_production_branch_only_returns_at_completed_epoch(self):
        identity = self.identities['restore2590-only']; fixture = self.target_spec('restore2590-only')
        args = self.trainer.parse_args(m.training_argv(identity, fixture['out'], fixture['adopted']))
        self.assertFalse(args.smoke); self.assertEqual(args.stop_after_epoch, 1); self.assertEqual(args.stop_after_updates, 0)
        with patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': '0,1'}): current = m.prepared_config(fixture, args)
        self.assertTrue(current['production_result_eligible'])  # Original field is preserved, independent diagnostic gate forbids production.
        self.assertFalse(current['transport_execution']['production_eligible']); self.assertTrue(current['transport_execution']['nonpaper'])
        self.assertEqual(identity['progress']['update'], 2590); self.assertTrue(identity['progress']['epoch_endpoint'])

    def test_no_other_origin_or_production_training_mode(self):
        with self.assertRaises(ValueError): m.origin_identity('train-production')
        self.assertEqual(set(m.MODES), {'smoke4-to6', 'restore2590-only'})
        for mode in m.MODES: self.assertNotIn('transport_execution', self.identities[mode]['config'])

    def test_driver_keeps_core_and_only_accepts_exact_bound_configs(self):
        fixture = self.target_spec('smoke4-to6'); identity = fixture['origin']
        args = self.trainer.parse_args(m.training_argv(identity, fixture['out'], fixture['adopted']))
        with patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': '0,1'}): current = m.prepared_config(fixture, args)
        parent = self.trainer.parent; prepare = self.trainer.prepare; main = self.trainer.main
        with m.trainer_driver(fixture, current):
            self.assertIs(self.trainer.main, main); self.assertIs(self.trainer.parent.objective_loss, parent.objective_loss)
            with patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': '0,1'}): self.assertEqual(self.trainer.prepare(args), current)
            self.trainer.parent.frozen_config(identity['config'], current)
            altered = copy.deepcopy(identity['config']); altered['physical_gpus'] = [3, 7]
            with self.assertRaises(ValueError): self.trainer.parent.frozen_config(altered, current)
        self.assertIs(self.trainer.parent, parent); self.assertIs(self.trainer.prepare, prepare)
        altered = copy.deepcopy(current); altered['lr'] *= 2
        with self.assertRaises(ValueError):
            with m.trainer_driver(fixture, altered): pass

    def test_claim_metadata_branch_and_expired_or_fixture_rejection(self):
        path, claim, _ = self.make_claim()
        # Metadata fixture only; this never calls run_diagnostic/binding_gate.
        actual, ready, context = m.validate_claim(path, 'smoke4-to6', metadata_fixture=True)
        self.assertEqual(actual['gpus'], claim['gpus']); self.assertTrue(ready['ready'])
        self.assertEqual(context['hostname'], socket.gethostname())
        with self.assertRaises(ValueError): m.validate_claim(path, 'smoke4-to6')
        for field, value in [('fixture_only', False), ('real_idle_claim', True), ('candidate_source_sha256', 'f' * 64)]:
            changed = copy.deepcopy(claim); changed[field] = value; m.atomic(path, changed)
            with self.subTest(field=field), self.assertRaises(ValueError): m.validate_claim(path, 'smoke4-to6', metadata_fixture=True)
        changed = copy.deepcopy(claim); changed['gpus'][0]['last_observed_utc'] = (datetime.now().astimezone() - timedelta(seconds=241)).isoformat()
        m.atomic(path, changed)
        with self.assertRaises(ValueError): m.validate_claim(path, 'smoke4-to6', metadata_fixture=True)

    def test_live_consumer_handoff_is_rejected_without_killing_it(self):
        path, claim, handoff = self.make_claim(); receipt = m.read(handoff)
        receipt['consumer_identity'] = self.auto.process_identity(os.getpid()); m.atomic(handoff, receipt)
        claim['exclusive_handoff']['sha256'] = m.sha(handoff); m.atomic(path, claim)
        with self.assertRaises(ValueError): m.validate_claim(path, 'smoke4-to6', metadata_fixture=True)

    def test_shared_lock_collision_is_fail_fast_in_isolated_fixture(self):
        recovery = self.root / 'recovery'; campaign = self.root / 'campaign'; campaign.mkdir()
        path = campaign / 'controller.lock'; path.touch()
        import fcntl
        with path.open('a') as held, patch.object(m, 'CAMPAIGN', campaign), patch.object(m, 'RECOVERY', recovery):
            fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with self.assertRaises(BlockingIOError):
                with m.exclusive_locks(): pass

    def test_rank_fixture_is_rejected_before_cuda_or_main(self):
        fixture = self.target_spec('smoke4-to6'); path = self.root / 'spec.json'; m.atomic(path, fixture)
        with patch.object(self.trainer.torch.cuda, 'device_count', side_effect=AssertionError('Fixture must not touch CUDA')):
            with self.assertRaises(ValueError): m.rank_main(path)

    def test_registered_watcher_and_certified_snapshot_must_match(self):
        path, claim, handoff = self.make_claim()
        receipt = m.read(handoff); receipt['certified_window_ids'] = ['another_window']; m.atomic(handoff, receipt)
        claim['exclusive_handoff']['sha256'] = m.sha(handoff); m.atomic(path, claim)
        with self.assertRaises(ValueError): m.validate_claim(path, 'smoke4-to6', metadata_fixture=True)

    def test_only_owned_new_session_group_is_terminated(self):
        environment = os.environ.copy(); environment['CUDA_VISIBLE_DEVICES'] = ''
        child = subprocess.Popen([sys.executable, '-B', '-c', 'import time;time.sleep(20)'],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            start_new_session=True, env=environment)
        try:
            identity = self.auto.process_identity(child.pid)
            wrong = dict(identity); wrong['start_ticks'] += 1
            rejected = m.stop_owned_group(child, wrong)
            self.assertEqual(rejected['status'], 'UNKNOWN_NO_SIGNAL_WITHOUT_OWN_IDENTITY')
            self.assertIsNone(child.poll())
            stopped = m.stop_owned_group(child, identity)
            self.assertEqual(stopped['status'], 'OWNED_SUPERVISOR_EXITED_AFTER_SIGTERM')
            self.assertFalse(stopped['new_execution_permitted']); self.assertIsNotNone(child.poll())
        finally:
            if child.poll() is None: child.terminate(); child.wait(timeout=5)

    def test_uncertain_diagnostic_owner_prevents_new_attempt(self):
        campaign = self.root / 'campaign'; campaign.mkdir(); recovery = self.root / 'recovery'
        m.atomic(self.root / 'ACTIVE_JOB.json', {'state': 'UNCERTAIN_MANUAL_REVIEW_REQUIRED'})
        with patch.object(m, 'CAMPAIGN', campaign), patch.object(m, 'RECOVERY', recovery), patch.object(m, 'HERE', self.root):
            with self.assertRaises(ValueError):
                with m.exclusive_locks(): pass

    def test_owned_initial_qualification_is_historical_not_re_timestamped(self):
        helper = m.load('owned_handover')
        before = (helper.NODE / 'REQUEST.json').read_bytes()
        origin, context = helper.initial_allocation(self.auto)
        self.assertEqual([row['index'] for row in origin['gpus']], [4, 5])
        self.assertEqual(origin['eligibility_at'], '2026-12-03T09:20:19.027041+08:00')
        self.assertTrue(all(row['sampled_idle_seconds'] >= 600 and row['idle_observations'] >= 6 for row in origin['gpus']))
        self.assertFalse(any(self.auto.fresh_candidate(row, set()) for row in origin['gpus']))
        self.assertEqual(context['boot_id'], m.read(helper.NODE / 'BOOTSTRAP_CUDA_MAPPING.json')['boot_id'])
        self.assertEqual((helper.NODE / 'REQUEST.json').read_bytes(), before)

    def test_owned_claim_is_blocked_before_real_epoch1_migration_boundary(self):
        helper = m.load('owned_handover'); origin, _ = helper.initial_allocation(self.auto)
        claim = {'schema': helper.SCHEMA, 'acquisition_kind': 'continuous_owned_allocation',
            'allocation_id': helper.ALLOCATION_ID, 'node': 'local', 'real_idle_claim': False, 'fixture_only': False,
            'candidate_source_sha256': m.sha(PATH), 'mode': 'smoke4-to6', 'gpus': origin['gpus'],
            'origin_611_claim_sha256': helper.INITIAL_PINS['REQUEST.json'], 'global_epoch1_seal_sha256': '0' * 64,
            'source_sha256': {key: pin for key, (_, pin) in m.SOURCE_PINS.items()}}
        path = self.root / 'blocked_owned_claim.json'; m.atomic(path, claim)
        with self.assertRaises(ValueError): m.validate_claim(path, 'smoke4-to6')
        with self.assertRaises(ValueError): m.validate_claim(path, 'smoke4-to6', metadata_fixture=True)

    def test_owned_launch_freshness_uses_new_handover_not_old_idle_timestamp(self):
        helper = m.load('owned_handover'); origin, _ = helper.initial_allocation(self.auto)
        handoff = self.root / 'owned_handoff.json'; m.atomic(handoff, {'at': m.now()})
        claim = {'acquisition_kind': 'continuous_owned_allocation', 'gpus': origin['gpus'], 'exclusive_handoff': {'path': str(handoff)}}
        self.assertTrue(m.allocation_still_valid(claim))
        m.atomic(handoff, {'at': (datetime.now().astimezone() - timedelta(seconds=241)).isoformat()})
        with self.assertRaises(ValueError): m.allocation_still_valid(claim)

    def test_v1_lock_is_shared_and_no_live_file_is_touched(self):
        campaign = self.root / 'campaign2'; campaign.mkdir(); recovery = self.root / 'recovery2'
        lock = recovery / 'auto_handoff/claim.lock'; lock.parent.mkdir(parents=True); lock.touch()
        import fcntl
        with lock.open('a') as held, patch.object(m, 'CAMPAIGN', campaign), patch.object(m, 'RECOVERY', recovery):
            fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with self.assertRaises(BlockingIOError):
                with m.exclusive_locks(): pass

    def test_tree_schema_fixture_cannot_omit_or_claim_a_live_identity(self):
        helper = m.load('owned_handover'); _, context = helper.initial_allocation(self.auto)
        dead = {'pid': 999999999, 'uid': os.getuid(), 'start_ticks': 1, 'role': 'CPU_SCHEMA_FIXTURE'}
        tree = {'schema': helper.TREE_SCHEMA, 'status': 'PASS_OWNED_TREE_TERMINAL', 'allocation_id': helper.ALLOCATION_ID,
            'fixture_only': False, 'root_verified': True, 'all_owned_descendants_enumerated': True,
            'supervisor_and_ranks_exited': True, 'hostname': context['hostname'], 'boot_id': context['boot_id'],
            'source_sha256': 'cpu_schema_fixture', 'processes': [dead], 'files_sha256': {}}
        path = self.root / 'CPU_SCHEMA_FIXTURE_ONLY.json'; m.atomic(path, tree)
        helper.validate_tree(path, helper.ALLOCATION_ID, context, [dead], self.auto, 'cpu_schema_fixture')
        live = {**self.auto.process_identity(os.getpid()), 'role': 'OWN_CPU_TEST_PROCESS'}
        with self.assertRaises(ValueError): helper.validate_tree(path, helper.ALLOCATION_ID, context, [live], self.auto)
        tree['processes'] = [live]; m.atomic(path, tree)
        with self.assertRaises(ValueError): helper.validate_tree(path, helper.ALLOCATION_ID, context, [live], self.auto)

    def test_prior_frozen_sources_are_unchanged(self):
        self.assertEqual(m.sha(m.RECOVERY / 'transport_v3_gpu_candidate/diagnostic.py'), 'ec1977f80999d31f892c51fe18a44ab2b9a0e0cebb4c4b463e21a7ce007c71af')
        self.assertEqual(m.sha(m.RECOVERY / 'transport_v3_prepare/transport_resume_driver.py'), '97173df4c0545d705e84f740a7af02da5c4e21c3042ede601c703aabbe91f3df')
        self.assertEqual(m.sha(m.RECOVERY / 'auto_handoff_v2.py'), '611f0cfb1413eead078db819e042acde7ce04535b33fc01f8397e6308e11d1ec')

    def test_new_entry_rejects_fresh_runtime_claims_even_with_real_flags(self):
        path, claim, _ = self.make_claim()
        claim.update(real_idle_claim=True, fixture_only=False)
        m.atomic(path, claim)
        with self.assertRaisesRegex(ValueError, 'restricted to the fixed local owned allocation'):
            m.validate_claim(path, 'smoke4-to6')


if __name__ == '__main__': unittest.main(verbosity=2)
