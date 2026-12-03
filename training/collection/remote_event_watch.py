"""One connection, Linux inotify+pidfd, finite registered campaign events only.

No model libraries, GPU probes, timer polling, restart or process signals.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import re
import selectors
import struct
import time
from pathlib import Path

ARMS = ('no_rhfc', 'no_tiger_soft_prior', 'no_extra_kl', 'injected_weight_1')
EPOCH_PATTERN = re.compile(r'^runs/(' + '|'.join(ARMS) + r')/reports/epoch([1-4])/COMPLETE$')
MAX_EPOCH_EVENTS = 16
MAX_SECONDS = 30 * 86400
EVENT_STRUCT = struct.Struct('iIII')
IN_CLOSE_WRITE, IN_MOVED_TO, IN_CREATE = 0x8, 0x80, 0x100
IN_Q_OVERFLOW, IN_IGNORED, IN_ISDIR = 0x4000, 0x8000, 0x40000000
MASK = IN_CLOSE_WRITE | IN_MOVED_TO | IN_CREATE


def emit(value):
    print(json.dumps(value, ensure_ascii=False, allow_nan=False), flush=True)


def identity(pid):
    p = Path('/proc') / str(pid)
    fields = (p / 'stat').read_text().rsplit(')', 1)[1].split()
    return {'pid': pid, 'uid': p.stat().st_uid, 'start_ticks': int(fields[19])}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def install_deadline(selector, seconds, label):
    """One kernel timerfd event; avoids epoll's signed-32bit millisecond timeout."""
    class Timespec(ctypes.Structure):
        _fields_ = [('seconds', ctypes.c_long), ('nanoseconds', ctypes.c_long)]
    class Itimer(ctypes.Structure):
        _fields_ = [('interval', Timespec), ('value', Timespec)]
    libc = ctypes.CDLL(None, use_errno=True)
    libc.timerfd_create.argtypes = [ctypes.c_int, ctypes.c_int]
    libc.timerfd_create.restype = ctypes.c_int
    libc.timerfd_settime.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.POINTER(Itimer), ctypes.c_void_p]
    libc.timerfd_settime.restype = ctypes.c_int
    timer = libc.timerfd_create(1, os.O_CLOEXEC | os.O_NONBLOCK)  # CLOCK_MONOTONIC
    if timer < 0: raise OSError(ctypes.get_errno(), 'timerfd_create')
    seconds = max(float(seconds), 1e-9)
    whole = int(seconds); nanos = max(1, int((seconds - whole) * 1_000_000_000))
    spec = Itimer(Timespec(0, 0), Timespec(whole, nanos))
    if libc.timerfd_settime(timer, 0, ctypes.byref(spec), None) < 0:
        error = ctypes.get_errno(); os.close(timer); raise OSError(error, 'timerfd_settime')
    selector.register(timer, selectors.EVENT_READ, label)
    return timer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--campaign', required=True)
    parser.add_argument('--timeout-seconds', type=int, default=MAX_SECONDS)
    args = parser.parse_args()
    if not 0 < args.timeout_seconds <= MAX_SECONDS:
        raise ValueError('Deadline must be positive and at most30 days')
    root = Path(args.campaign).resolve(strict=True)
    selector = selectors.DefaultSelector()
    libc = ctypes.CDLL(None, use_errno=True)
    libc.inotify_init1.argtypes = [ctypes.c_int]; libc.inotify_init1.restype = ctypes.c_int
    libc.inotify_add_watch.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_uint32]
    libc.inotify_add_watch.restype = ctypes.c_int
    fd = libc.inotify_init1(os.O_CLOEXEC | os.O_NONBLOCK)
    if fd < 0: raise OSError(ctypes.get_errno(), 'inotify_init1')
    selector.register(fd, selectors.EVENT_READ, 'inotify')
    directories, seen, bound_pid = {}, {}, None
    deadline = time.monotonic() + args.timeout_seconds
    timer = install_deadline(selector, args.timeout_seconds, 'deadline')

    def refresh_watches():
        candidates = [root, root / 'runs']
        for arm in ARMS:
            arm_root = root / 'runs' / arm
            candidates += [arm_root, arm_root / 'reports']
            candidates += [arm_root / 'reports' / f'epoch{e}' for e in (1, 2, 3, 4)]
        known = set(directories.values())
        for directory in candidates:
            if directory in known or not directory.is_dir(): continue
            if directory.is_symlink(): raise ValueError('Refuse symlink event directory')
            wd = libc.inotify_add_watch(fd, os.fsencode(directory), MASK)
            if wd < 0: raise OSError(ctypes.get_errno(), 'inotify_add_watch')
            directories[wd] = directory

    def send_marker(relative):
        path = root / relative
        if not path.is_file(): return False
        if path.is_symlink(): raise ValueError('Refuse symlink campaign seal')
        raw = path.read_bytes()
        payload = json.loads(raw)
        digest = sha(raw)
        if relative in seen:
            if seen[relative] != digest: raise ValueError('Previously emitted seal was changed')
            return False
        match = EPOCH_PATTERN.fullmatch(relative)
        kind = 'epoch' if match else 'final' if relative == 'COMPLETE.json' else 'failure'
        if kind == 'epoch':
            if payload.get('status') != 'PASS' or payload.get('arm') != match[1] or payload.get('epoch') != int(match[2]):
                raise ValueError('Wrong sealed arm/epoch identity')
        elif kind == 'final' and payload.get('status') != 'PASS':
            raise ValueError('Final completion is notPASS')
        seen[relative] = digest
        if sum(bool(EPOCH_PATTERN.fullmatch(name)) for name in seen) > MAX_EPOCH_EVENTS:
            raise ValueError('Too many epoch events')
        emit({'event': kind, 'relative_path': relative, 'sha256': digest, 'seal': payload})
        return kind in ('final', 'failure')

    def scan_existing_once():
        for epoch in (1, 2, 3, 4):
            for arm in ARMS:
                send_marker(f'runs/{arm}/reports/epoch{epoch}/COMPLETE')
        if send_marker('FAILED.json'): return True
        return send_marker('COMPLETE.json')

    try:
        refresh_watches()  # Install first, then snapshot, so creation races cannot be lost.
        if scan_existing_once(): return
        receipt = json.loads((root / 'CONTROLLER_STARTED.json').read_text())
        config_sha = sha((root / 'experiment_config.json').read_bytes())
        if receipt.get('config_sha256') != config_sha:
            raise ValueError('Registered executor/config fingerprint differs')
        actual = identity(int(receipt['pid']))
        if any(actual[key] != receipt[key] for key in ('pid', 'uid', 'start_ticks')):
            raise ValueError('Registered executor PID identity differs')
        if not hasattr(os, 'pidfd_open'):
            raise RuntimeError('pidfd_open unavailable; no polling fallback is permitted')
        bound_pid = os.pidfd_open(actual['pid'], 0)
        selector.register(bound_pid, selectors.EVENT_READ, 'controller_pidfd')
        emit({'event': 'watch_ready', 'controller': actual, 'inotify': True, 'pidfd': True,
              'config_sha256': config_sha,
              'deadline_seconds': args.timeout_seconds, 'periodic_GPU_queries': False})
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                emit({'event': 'timeout', 'reason': 'Thirty-day finite event deadline reached'})
                return 2
            events = selector.select()  # One kernel deadline event, no periodic timeout polling.
            # Always consume inotify before pidfd: final/FAIL is written before executor exits.
            events.sort(key=lambda event: event[0].data != 'inotify')
            for key, _ in events:
                if key.data == 'deadline':
                    emit({'event': 'timeout', 'reason': 'Finite timerfd deadline reached'})
                    return 2
                if key.data == 'controller_pidfd':
                    if scan_existing_once(): return 0
                    emit({'event': 'executor_exit_without_final_seal', 'controller': actual})
                    return 3
                try:
                    data = os.read(fd, 1024 * 1024)
                except BlockingIOError:
                    continue
                offset = 0
                for _unused in range(len(data) // EVENT_STRUCT.size + 1):
                    if offset + EVENT_STRUCT.size > len(data): break
                    wd, mask, _cookie, length = EVENT_STRUCT.unpack_from(data, offset)
                    offset += EVENT_STRUCT.size
                    name = data[offset:offset + length].split(b'\0', 1)[0].decode()
                    offset += length
                    if mask & IN_Q_OVERFLOW:
                        raise RuntimeError('inotify queue overflow; refuse incomplete event collection')
                    if mask & IN_IGNORED:
                        directories.pop(wd, None); continue
                    directory = directories.get(wd)
                    if directory is None: continue
                    if mask & IN_ISDIR:
                        refresh_watches()
                        # Newly created epoch/report directories may already contain an atomic seal.
                        if scan_existing_once(): return 0
                        continue
                    if not mask & (IN_CLOSE_WRITE | IN_MOVED_TO): continue
                    path = directory / name
                    relative = path.relative_to(root).as_posix()
                    if relative in ('COMPLETE.json', 'FAILED.json') or EPOCH_PATTERN.fullmatch(relative):
                        if send_marker(relative): return 0
    finally:
        selector.close(); os.close(fd); os.close(timer)
        if bound_pid is not None: os.close(bound_pid)


if __name__ == '__main__':
    try:
        raise SystemExit(main() or 0)
    except Exception as error:
        emit({'event': 'watcher_error', 'error': repr(error)})
        raise
