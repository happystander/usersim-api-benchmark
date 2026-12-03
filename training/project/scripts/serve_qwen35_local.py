#!/usr/bin/env python3
"""Experiment-local vLLM 0.18 server with an audited allowed-token mask fix.

The installed vLLM files are never changed. Python multiprocessing re-executes
this file as ``__mp_main__`` so the patch is applied before each spawned engine
or tensor-parallel worker starts. Keep this file as the real __main__; do not
replace this entry point with runpy.run_module(api_server, run_name='__main__').

QWEN35_RUNTIME_PATCH_EVIDENCE_DIR optionally records one atomic JSON per process.
``--runtime-patch-self-test`` exercises real InputBatch methods in parent and a
spawned child on CPU only; all other arguments are normal api_server arguments.
"""
from __future__ import annotations

import functools
import hashlib
import importlib.metadata
import inspect
import json
import multiprocessing
import os
from pathlib import Path
import sys
import tempfile
import time


EXPECTED_VLLM_VERSION = "0.18.0"
EXPECTED_INPUT_BATCH_SHA256 = "6e7cd9cd1bc83b39b987b00e72657026902661c183ec2d13798fa1b65f640a98"
PATCH_ID = "qwen35-vllm018-allowed-mask-v1"
EVIDENCE_ENV = "QWEN35_RUNTIME_PATCH_EVIDENCE_DIR"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def install_runtime_patch(*, expected_source_sha256: str = EXPECTED_INPUT_BATCH_SHA256) -> dict:
    """Fail closed on source drift; patch CPU state transitions, not sampling."""
    version = importlib.metadata.version("vllm")
    if version != EXPECTED_VLLM_VERSION:
        raise RuntimeError(f"Runtime patch requires vLLM {EXPECTED_VLLM_VERSION}, got {version}")
    import torch
    from vllm.v1.worker.gpu_input_batch import InputBatch

    source = Path(inspect.getsourcefile(InputBatch)).resolve()
    source_sha256 = _sha256(source)
    if source_sha256 != expected_source_sha256:
        raise RuntimeError(f"InputBatch source SHA mismatch: {source_sha256}; refusing runtime patch")
    installed = getattr(InputBatch, "_qwen35_runtime_patch_id", None)
    if installed is not None and installed != PATCH_ID:
        raise RuntimeError(f"Conflicting InputBatch runtime patch: {installed}")
    if installed is None:
        original_swap = InputBatch.swap_states
        original_condense = InputBatch.condense
        original_add = InputBatch.add_request

        @functools.wraps(original_swap)
        def swap_states(self, i1: int, i2: int):
            # Tensor row indexing returns views. Tuple assignment in the pinned
            # upstream method aliases the second RHS after its first write.
            mask = self.allowed_token_ids_mask_cpu_tensor
            saved = None
            if mask is not None and not self.is_pooling_model:
                saved = (mask[i1].clone(), mask[i2].clone())
            result = original_swap(self, i1, i2)
            if saved is not None:
                mask[i1].copy_(saved[1])
                mask[i2].copy_(saved[0])
            return result

        @functools.wraps(original_condense)
        def condense(self):
            result = original_condense(self)
            mask = self.allowed_token_ids_mask_cpu_tensor
            if mask is not None:
                # Includes upstream early returns for empty/no-hole batches.
                mask[self.num_reqs:].zero_()
            return result

        @functools.wraps(original_add)
        def add_request(self, request):
            index = original_add(self, request)
            mask = self.allowed_token_ids_mask_cpu_tensor
            params = request.sampling_params
            if mask is not None and not getattr(params, "allowed_token_ids", None):
                # Upstream initializes constrained requests, but leaves a reused
                # unrestricted slot untouched. No metadata copy occurs in add.
                mask[index].zero_()
            return index

        InputBatch.swap_states = swap_states
        InputBatch.condense = condense
        InputBatch.add_request = add_request
        InputBatch._qwen35_runtime_patch_id = PATCH_ID

    evidence = {
        "status": "PASS", "patch_id": PATCH_ID,
        "vllm_version": version, "source_path": str(source),
        "source_sha256": source_sha256,
        "launcher_path": str(Path(__file__).resolve()),
        "launcher_sha256": _sha256(Path(__file__)),
        "methods": ["InputBatch.swap_states", "InputBatch.condense", "InputBatch.add_request"],
        "pid": os.getpid(), "parent_pid": os.getppid(),
        "entry_module": __name__, "time_unix": time.time(),
        "cuda_initialized": torch.cuda.is_initialized(),
    }
    directory = os.environ.get(EVIDENCE_ENV)
    if directory:
        target = Path(directory)
        target.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile("w", dir=target, prefix=f".{os.getpid()}.", delete=False) as stream:
            json.dump(evidence, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
            temporary = stream.name
        os.replace(temporary, target / f"{os.getpid()}.json")
    return evidence


def _cpu_probe() -> dict:
    """Actual InputBatch state operations; no model, CUDA, or distributed init."""
    import torch
    from vllm.sampling_params import SamplingParams
    from vllm.v1.worker.gpu_input_batch import CachedRequestState, InputBatch

    batch = InputBatch(4, 16, 16, torch.device("cpu"), False, 64, [], [])

    def request(name, allowed):
        return CachedRequestState(name, [1, 2], [], SamplingParams(temperature=1, allowed_token_ids=allowed), None, (), 0, [])

    batch.add_request(request("free", None))
    batch.add_request(request("restricted", [32, 33, 34, 35, 36]))
    batch.refresh_metadata()
    batch.swap_states(0, 1)
    sums_after_swap = batch.allowed_token_ids_mask_cpu_tensor.sum(dim=1).tolist()
    assert sums_after_swap == [59, 0, 0, 0], sums_after_swap
    batch.swap_states(0, 1)
    batch.remove_request("free")
    batch.condense()
    batch.refresh_metadata()
    batch.add_request(request("new_free", None))
    batch.refresh_metadata()
    exposed = batch.sampling_metadata.allowed_token_ids_mask.sum(dim=1).tolist()
    assert exposed == [59, 0], exposed
    assert not torch.cuda.is_initialized(), "CPU probe unexpectedly initialized CUDA"
    return {"status": "PASS", "pid": os.getpid(), "patch_id": getattr(InputBatch, "_qwen35_runtime_patch_id", None), "swap_mask_counts": sums_after_swap, "exposed_mask_counts": exposed, "cuda_initialized": torch.cuda.is_initialized(), "main_file": getattr(sys.modules["__main__"], "__file__", None)}


def _spawn_probe(connection):
    try:
        connection.send(_cpu_probe())
    finally:
        connection.close()


def self_test() -> dict:
    parent = _cpu_probe()
    context = multiprocessing.get_context("spawn")
    receiving, sending = context.Pipe(duplex=False)
    child = context.Process(target=_spawn_probe, args=(sending,))
    child.start()
    sending.close()
    try:
        if not receiving.poll(60):
            raise RuntimeError("Spawn patch probe did not return within 60 seconds")
        result = receiving.recv()
        child.join(10)
        if child.exitcode != 0 or result.get("patch_id") != PATCH_ID:
            raise RuntimeError(f"Spawn patch probe failed: {child.exitcode}, {result}")
        return {"status": "PASS", "parent": parent, "spawn_child": result}
    finally:
        receiving.close()
        if child.is_alive():
            child.terminate()
            child.join(10)


def main():
    if sys.argv[1:] == ["--runtime-patch-self-test"]:
        print(json.dumps(self_test(), sort_keys=True), flush=True)
        return
    # Match the upstream API entry point without replacing sys.modules[__main__].
    # Spawned workers therefore re-execute THIS file and install the same patch.
    from vllm.entrypoints.openai import api_server as api
    api.cli_env_setup()
    parser = api.make_arg_parser(api.FlexibleArgumentParser(description="vLLM OpenAI-Compatible RESTful API server (experiment-local mask fix)."))
    args = parser.parse_args()
    api.validate_parsed_serve_args(args)
    api.uvloop.run(api.run_server(args))


if __name__ in ("__main__", "__mp_main__"):
    _patch_evidence = install_runtime_patch()
    print("QWEN35_RUNTIME_PATCH " + json.dumps(_patch_evidence, sort_keys=True), flush=True)

if __name__ == "__main__":
    main()
