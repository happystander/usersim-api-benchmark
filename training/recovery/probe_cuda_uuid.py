"""Verify CUDA ordinal-to-UUID binding after a separate idle/NVML admission.

This guard never chooses a GPU, changes visibility, or creates a CUDA context.
Do not run it on a busy/unadmitted device. The only permitted CUDA driver calls
are initialization, identity queries, and the driver-version query below.
"""
from __future__ import annotations

import argparse
import ctypes
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import sys
import uuid


ALLOWED_APIS = (
    'cuInit', 'cuDeviceGetCount', 'cuDeviceGet', 'cuDeviceGetUuid_v2',
    'cuDeviceGetUuid', 'cuDeviceGetPCIBusId', 'cuDriverGetVersion',
)
BINDING_PATTERN = re.compile(
    r'(0|[1-9][0-9]*)=(GPU-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-'
    r'[0-9a-f]{4}-[0-9a-f]{12})\Z'
)


class GuardFailure(Exception):
    """Expected guard rejection; never authorizes a launch."""


class CUuuid(ctypes.Structure):
    _fields_ = [('bytes', ctypes.c_ubyte * 16)]


class JsonArgumentParser(argparse.ArgumentParser):
    def error(self, message):
        raise GuardFailure('Invalid arguments: ' + message)


def parse_bindings(specifications):
    if not specifications:
        raise GuardFailure('At least one --gpu INDEX=GPU-UUID binding is required')
    bindings = []
    for specification in specifications:
        match = BINDING_PATTERN.fullmatch(specification)
        if match is None:
            raise GuardFailure('Each --gpu must use a canonical nonnegative index and lowercase GPU UUID')
        bindings.append({'nvml_index': int(match[1]), 'expected_uuid': match[2]})
    if len({row['nvml_index'] for row in bindings}) != len(bindings):
        raise GuardFailure('Duplicate requested NVML index')
    if len({row['expected_uuid'] for row in bindings}) != len(bindings):
        raise GuardFailure('Duplicate requested GPU UUID')
    return bindings


def source_sha256():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def initial_receipt(environment):
    try:
        boot_id = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    except OSError:
        boot_id = None
    return {
        'status': 'FAIL', 'guard_version': 1,
        'at': datetime.now().astimezone().isoformat(),
        'hostname': socket.gethostname(), 'boot_id': boot_id,
        'environment': {
            'CUDA_VISIBLE_DEVICES': environment.get('CUDA_VISIBLE_DEVICES'),
            'CUDA_DEVICE_ORDER': environment.get('CUDA_DEVICE_ORDER'),
        },
        'source_sha256': source_sha256(),
        'allowed_CUDA_driver_APIs': list(ALLOWED_APIS),
        'API_calls': [], 'bindings': [],
        'CUDA_context_created': False, 'environment_modified': False,
        'does_not_replace_fresh_NVML_admission': True,
    }


def verify(specifications, *, environment=None, loader=None):
    """Return a PASS/FAIL receipt. Injectable loader enables CPU-only tests.

    No libcuda is loaded until syntax and the *existing* environment match.
    This function neither repairs visibility nor retries a failed CUDA call.
    """
    environment = os.environ if environment is None else environment
    receipt = initial_receipt(environment)
    stage = 'bindings_and_environment'
    try:
        expected = parse_bindings(specifications)
        receipt['expected_bindings'] = expected
        expected_visible = ','.join(str(row['nvml_index']) for row in expected)
        if environment.get('CUDA_VISIBLE_DEVICES') != expected_visible:
            raise GuardFailure('CUDA_VISIBLE_DEVICES must exactly equal the requested index CSV: ' + expected_visible)
        if environment.get('CUDA_DEVICE_ORDER') != 'PCI_BUS_ID':
            raise GuardFailure('CUDA_DEVICE_ORDER must already equal PCI_BUS_ID')

        stage = 'load_and_declare_driver_identity_APIs'
        if loader is None:
            loader = ctypes.CDLL
        driver = loader('libcuda.so.1')
        receipt['driver_library_requested'] = 'libcuda.so.1'
        signatures = {
            'cuInit': [ctypes.c_uint],
            'cuDeviceGetCount': [ctypes.POINTER(ctypes.c_int)],
            'cuDeviceGet': [ctypes.POINTER(ctypes.c_int), ctypes.c_int],
            'cuDeviceGetPCIBusId': [ctypes.POINTER(ctypes.c_char), ctypes.c_int, ctypes.c_int],
            'cuDriverGetVersion': [ctypes.POINTER(ctypes.c_int)],
        }
        functions = {}
        for name, arguments in signatures.items():
            function = getattr(driver, name)
            function.argtypes = arguments
            function.restype = ctypes.c_int
            functions[name] = function
        try:
            uuid_function = getattr(driver, 'cuDeviceGetUuid_v2')
            uuid_api = 'cuDeviceGetUuid_v2'
        except AttributeError:
            uuid_function = getattr(driver, 'cuDeviceGetUuid')
            uuid_api = 'cuDeviceGetUuid'
        uuid_function.argtypes = [ctypes.POINTER(CUuuid), ctypes.c_int]
        uuid_function.restype = ctypes.c_int
        functions[uuid_api] = uuid_function
        receipt['UUID_API'] = uuid_api

        def call(name, *arguments, rank=None):
            result = int(functions[name](*arguments))
            trace = {'api': name, 'return_code': result}
            if rank is not None:
                trace['rank'] = rank
            receipt['API_calls'].append(trace)
            if result != 0:
                raise GuardFailure(name + ' returned CUDA error ' + str(result))

        stage = 'cuInit'
        call('cuInit', 0)
        stage = 'driver_version'
        version = ctypes.c_int()
        call('cuDriverGetVersion', ctypes.byref(version))
        receipt['cuda_driver_version'] = version.value
        if version.value <= 0:
            raise GuardFailure('CUDA driver version is not positive')

        stage = 'visible_device_count'
        count = ctypes.c_int()
        call('cuDeviceGetCount', ctypes.byref(count))
        receipt['visible_device_count'] = count.value
        if count.value != len(expected):
            raise GuardFailure(f'Visible CUDA device count {count.value} does not equal {len(expected)} requested bindings')

        for rank, binding in enumerate(expected):
            stage = 'ordinal_identity_rank_' + str(rank)
            device = ctypes.c_int()
            call('cuDeviceGet', ctypes.byref(device), rank, rank=rank)
            identity = CUuuid()
            call(uuid_api, ctypes.byref(identity), device.value, rank=rank)
            actual_uuid = 'GPU-' + str(uuid.UUID(bytes=bytes(identity.bytes)))
            bus_buffer = ctypes.create_string_buffer(64)
            call('cuDeviceGetPCIBusId', bus_buffer, len(bus_buffer), device.value, rank=rank)
            pci_bus_id = bus_buffer.value.decode('ascii', errors='strict')
            row = {'rank': rank, **binding, 'CUDA_device_handle': device.value,
                   'actual_uuid': actual_uuid, 'pci_bus_id': pci_bus_id}
            receipt['bindings'].append(row)
            if not re.fullmatch(r'[0-9a-fA-F]{4,8}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]', pci_bus_id):
                raise GuardFailure('Invalid PCI bus ID at CUDA ordinal ' + str(rank))
            if actual_uuid != binding['expected_uuid']:
                raise GuardFailure('CUDA ordinal UUID does not match requested NVML UUID at rank ' + str(rank))

        receipt['status'] = 'PASS'
        receipt['stage'] = 'ALL_REQUESTED_ORDINAL_UUIDS_EXACTLY_MATCH'
        return receipt
    except Exception as error:
        receipt['status'] = 'FAIL'
        receipt['stage'] = stage
        receipt['error'] = type(error).__name__ + ': ' + str(error)
        return receipt


def main(argv=None):
    parser = JsonArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='append', help='Requested NVML INDEX=GPU-UUID, in CUDA rank order')
    try:
        args = parser.parse_args(argv)
        receipt = verify(args.gpu)
    except Exception as error:
        receipt = initial_receipt(os.environ)
        receipt.update(stage='arguments', error=type(error).__name__ + ': ' + str(error))
    print(json.dumps(receipt, ensure_ascii=False, allow_nan=False, sort_keys=True))
    return 0 if receipt['status'] == 'PASS' else 1


if __name__ == '__main__':
    sys.exit(main())
