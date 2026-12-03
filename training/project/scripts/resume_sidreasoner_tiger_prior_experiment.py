#!/usr/bin/env python3
"""Resume the sealed TIGER-prior experiment, waiting for transient busy GPUs.

The original controller and its source/configuration closure stay unchanged.
Only resource acquisition is extended: a GPU probe reporting occupation is
retried after an interruptible wait. All checkpoint, journal, seal, reporting,
and final coverage behavior is inherited from the frozen controller.
"""
from __future__ import annotations

import argparse
import fcntl
from pathlib import Path
import signal
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / p) for p in ('scripts', 'src', 'vendor/decider')]
import run_sidreasoner_tiger_prior_experiment as base

WRAPPER = Path(__file__).resolve()
RECOVERY_DIRECTORY = 'recovery_20261019'
RETRY_SECONDS = 10


def manifest_path(out):
    return Path(out) / RECOVERY_DIRECTORY / 'manifest.json'


def expected_manifest(out, config):
    """Bind the added entry point to the original prepared experiment."""
    out = Path(out).resolve()
    parent = out / 'experiment_config.json'
    base.require(base.read(parent) == config, 'Recovery parent configuration changed')
    prepared = base.read(out / 'PREPARED.json')
    base.require(prepared.get('status') == 'PASS' and
                 prepared.get('config_sha256') == base.sha256_file(parent),
                 'Recovery parent configuration differs from PREPARED identity')
    base.verify_frozen(config)
    return {
        'schema': 'sidreasoner_tiger_prior_recovery_v1',
        'parent_config': str(parent),
        'parent_config_sha256': base.sha256_file(parent),
        'parent_source_sha256': config['source_sha256'],
        'recovery_source': str(WRAPPER),
        'recovery_source_sha256': base.sha256_file(WRAPPER),
        'retry_seconds': RETRY_SECONDS,
        'change': 'Retry only GPU-probe occupation; inherit all frozen experiment stages and seals',
    }


def prepare_recovery(out):
    """Create a separate immutable manifest without rewriting original files."""
    out = Path(out).resolve()
    config = base.read(out / 'experiment_config.json')
    expected = expected_manifest(out, config)
    path = manifest_path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    with (path.parent / 'prepare.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if path.exists():
            base.require(base.read(path) == expected, 'Recovery manifest changed')
        else:
            base.atomic_json(path, expected)
    return config


def verify_recovery(out, config):
    path = manifest_path(out)
    base.require(path.is_file(), 'Recovery manifest missing; run --prepare-only first')
    base.require(base.read(path) == expected_manifest(out, config), 'Recovery manifest changed')


def is_probe_occupation(error):
    """Do not retry lock, child-spawn, filesystem, or unrelated EAGAIN errors."""
    probe_code = getattr(base.probe_gpu, '__code__', None)
    trace = error.__traceback__
    while trace is not None:
        if probe_code is not None and trace.tb_frame.f_code is probe_code:
            return str(error).startswith('GPU is occupied: ')
        trace = trace.tb_next
    return False


class RecoveryController(base.Controller):
    def __init__(self, out, config):
        verify_recovery(out, config)
        super().__init__(out, config)
        self.recovery_manifest_sha256 = base.sha256_file(manifest_path(out))
        self.state['recovery_manifest'] = str(manifest_path(out))
        self.state['recovery_manifest_sha256'] = self.recovery_manifest_sha256

    def verify_sources(self):
        base.require(base.sha256_file(manifest_path(self.out)) == self.recovery_manifest_sha256,
                     'Recovery manifest changed after controller initialization')
        verify_recovery(self.out, self.config)

    def wait_until_free(self, domain):
        index, uuid = base.GPU_ASSIGNMENTS[domain]
        while not self.stop.is_set():
            self.verify_sources()
            try:
                return base.probe_gpu(index, uuid)
            except BlockingIOError as error:
                if not is_probe_occupation(error):
                    raise
                self.status(domain, state='waiting_for_gpu', reason=str(error),
                            retry_seconds=RETRY_SECONDS)
                self.stop.wait(RETRY_SECONDS)
        raise ValueError('Controller stop requested while waiting for GPU')

    def command(self, command, domain, stage, gpu=None):
        while True:
            self.verify_sources()
            if gpu is not None:
                self.wait_until_free(domain)
            try:
                return super().command(command, domain, stage, gpu)
            except BlockingIOError as error:
                # The second probe in the original command closes most of the
                # wait/spawn race; retry only if that exact probe found a user.
                if gpu is None or not is_probe_occupation(error):
                    raise
                self.status(domain, state='waiting_for_gpu', reason=str(error),
                            retry_seconds=RETRY_SECONDS)
                if self.stop.wait(RETRY_SECONDS):
                    raise ValueError('Controller stop requested while waiting for GPU') from error

    def domain(self, domain):
        while True:
            self.verify_sources()
            self.wait_until_free(domain)
            try:
                # Original domain() also has a bare probe before training.
                # Its context manager releases the domain lock on exception.
                # Re-entry validates/skips sealed outputs and resumes journals.
                return super().domain(domain)
            except BlockingIOError as error:
                if not is_probe_occupation(error):
                    raise
                self.status(domain, state='waiting_for_gpu', reason=str(error),
                            retry_seconds=RETRY_SECONDS)
                if self.stop.wait(RETRY_SECONDS):
                    raise ValueError('Controller stop requested while waiting for GPU') from error


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', default=str(base.DEFAULT_OUT))
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args(argv)
    out = Path(args.out).resolve()
    if args.prepare_only:
        prepare_recovery(out)
        return
    # The same lock as the original controller prevents concurrent writers.
    with (out / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config = base.read(out / 'experiment_config.json')
        controller = RecoveryController(out, config)
        if (out / 'COMPLETE').exists():
            base.seals(out)
            controller.audit_expected()
            return
        signal.signal(signal.SIGTERM, lambda *_: controller.stop.set())
        signal.signal(signal.SIGINT, lambda *_: controller.stop.set())
        controller.run()


if __name__ == '__main__':
    main()
