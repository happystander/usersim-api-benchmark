#!/usr/bin/env python3
"""Wait for Qwen3, evaluate the teacher, label soft data, then train Decider.

This new outer controller never writes old training controls. It owns only its
child process groups and releases teacher GPUs before the training controller.
--prepare is CPU-only; --run requires the exact prepared source hashes.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
from urllib.request import ProxyHandler, build_opener

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_decider_mixed_distill_campaign as training
from append_mixed_experiment_report import append_immutable_report

OUT = ROOT / "runs/decider_mixed_hist20_distill_20261001"
DATA = ROOT / "data/processed/decider_mixed_kuaisar100k_movielens100k_mmluall_hist20_v1/native"
MODEL = ROOT / "models/Qwen3.5-9B"
PYTHON = ROOT / ".venv-decider/bin/python"
TEACHER_PYTHON = Path("/home/lyq/anaconda3/envs/vllm/bin/python")
DEVICES = (0, 3, 6, 7)
PORT = 18304
TEACHER_COMMUNICATION = {"NCCL_P2P_DISABLE": "1", "NCCL_IB_DISABLE": "1",
                         "NCCL_DEBUG": "INFO", "NCCL_DEBUG_SUBSYS": "INIT,GRAPH,NET"}
DATA_AUDIT = ROOT / "results/mixed_hist20_data_preflight_final_audit.json"
STOP = False
atomic, sha, read, require, now = training.atomic, training.sha, training.read, training.require, training.now


def status(out, state, **values):
    atomic(out / "outer_status.json", {"state": state, "pid": os.getpid(), "updated_at": now(), **values})


def check_stop(out):
    if STOP or (out / "STOP").exists() or (out / "OUTER_STOP").exists():
        raise InterruptedError("New mixed experiment received a stop request")


def environment(*, gpu=False):
    result = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(map(str, DEVICES)) if gpu else "", OMP_NUM_THREADS="1",
                  MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false",
                  PYTHONUNBUFFERED="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    result.pop("PYTHONPATH", None)
    result.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    if gpu:
        result.update(TEACHER_COMMUNICATION)
        result["QWEN35_RUNTIME_PATCH_EVIDENCE_DIR"] = str(OUT / "runtime_patch_evidence")
        result["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    return result


def specification(out):
    files = [Path(__file__).resolve(), ROOT / "scripts/run_decider_mixed_distill_campaign.py",
             ROOT / "scripts/serve_qwen35_local.py",
             ROOT / "scripts/prepare_qwen35_teacher.py", ROOT / "scripts/collect_qwen35_option_probabilities.py",
             ROOT / "scripts/report_qwen35_teacher_ood.py", ROOT / "scripts/append_mixed_experiment_report.py",
             ROOT / "scripts/train_decider_mixed_distill.py", ROOT / "src/decider_usersim/mixed_distill.py",
             ROOT / "src/decider_usersim/runtime.py", ROOT / "src/decider_usersim/data.py",
             ROOT / "scripts/evaluate_qwen_hist50_ood.py", ROOT / "scripts/report_qwen_hist50_ood.py",
             ROOT / "scripts/run_decider_latest_rating_ood.py"]
    return {"schema": 1, "out": str(out.resolve()), "model": str(MODEL), "data": str(DATA),
            "teacher_python": str(TEACHER_PYTHON), "training_python": str(PYTHON),
            "previous_qwen_campaign": str(training.QWEN_GATE), "physical_gpus": list(DEVICES),
            "tensor_parallel_size": 4, "enforce_eager": True, "disable_custom_all_reduce": True,
            "async_scheduling": False,
            "runtime_check_input": str(OUT / "teacher_runtime_inputs.jsonl"),
            "runtime_check_input_sha256": sha(OUT / "teacher_runtime_inputs.jsonl"),
            "runtime_check_records": 128,
            "teacher_soft_input_preflight": str(OUT / "teacher_soft_input_preflight.json"),
            "compatible_completed_collector_sources": [
                "fe3a5a73efba8a9417c2d150df2037733d72d08c5007fb4eb33223b82dad5be3",
                sha(ROOT / "scripts/collect_qwen35_option_probabilities.py")],
            "runtime_patch_evidence_directory": str(OUT / "runtime_patch_evidence"),
            "worker_multiprocessing_method": "spawn",
            "teacher_communication_environment": TEACHER_COMMUNICATION,
            "port": PORT, "max_model_len": 16384,
            "max_num_seqs": 32, "gpu_memory_utilization": .88,
            "served_model_name": "qwen35_9b_instruct", "teacher_repo": "Qwen/Qwen3.5-9B",
            "teacher_revision": "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
            "order": ["previous_qwen_complete", "teacher_runtime_check", "teacher_ood_pilot", "teacher_ood", "teacher_ood_report_append",
                      "teacher_soft", "release_teacher_gpus", "training_cpu_preflight", "training_campaign"],
            "source_sha256": {str(path): sha(path) for path in files}}


def prepare(out):
    out.mkdir(parents=True, exist_ok=True)
    config = specification(out)
    path = out / "outer_campaign.json"
    if path.exists():
        require(read(path) == config, "Existing outer campaign source/config changed; inspect before preparing a new revision")
    else:
        atomic(path, config)
    return config


def verify(config):
    require(config == specification(Path(config["out"])), "Prepared outer campaign changed")


def stop_child(process, *, timeout=180):
    """Only a Popen created with start_new_session=True may be passed here."""
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline = time.monotonic() + timeout
    while process.poll() is None and time.monotonic() < deadline:
        time.sleep(1)
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=30)


def run_child(out, stage, command, *, server=None):
    with (out / (stage + ".log")).open("ab", buffering=0) as logfile:
        process = subprocess.Popen(command, cwd=ROOT, env=environment(), stdin=subprocess.DEVNULL,
                                   stdout=logfile, stderr=subprocess.STDOUT, start_new_session=True)
        atomic(out / (stage + "_launch.json"), {"pid": process.pid, "argv": command, "started_at": now()})
        try:
            while process.poll() is None:
                check_stop(out)
                if server is not None:
                    require(server.poll() is None, "Owned teacher server exited during inference")
                status(out, stage, child_pid=process.pid)
                time.sleep(10)
            require(process.returncode == 0, f"{stage} failed with code {process.returncode}; see {stage}.log")
        except BaseException:
            stop_child(process)
            raise


def server_command(config):
    return [config["teacher_python"], str(ROOT / "scripts/serve_qwen35_local.py"), "--model", config["model"],
            "--host", "127.0.0.1", "--port", str(config["port"]), "--served-model-name", config["served_model_name"],
            "--tensor-parallel-size", str(config["tensor_parallel_size"]), "--enforce-eager", "--disable-custom-all-reduce",
            "--no-async-scheduling",
            "--dtype", "bfloat16", "--max-model-len", "16384",
            "--max-num-seqs", "32", "--max-num-batched-tokens", "16384", "--gpu-memory-utilization", ".88",
            "--enable-prefix-caching", "--logprobs-mode", "processed_logprobs", "--generation-config", "vllm"]


def collector_command(config, *, stage, pilot=False):
    out = Path(config["out"])
    soft = stage == "teacher_soft"
    input_path = (DATA / "teacher_inputs.jsonl" if soft else
                  Path(config["runtime_check_input"]) if stage == "teacher_runtime_check" else
                  out / "teacher_ood_inputs.jsonl")
    command = [config["teacher_python"], str(ROOT / "scripts/collect_qwen35_option_probabilities.py"),
               "--input", str(input_path),
               "--out", str(out / stage), "--model", config["model"],
               "--model-proof", str(out / "teacher_model_inventory.json"),
               "--served-model-name", config["served_model_name"],
               "--base-url", f"http://127.0.0.1:{config['port']}/v1", "--concurrency", "32"]
    if pilot:
        command += ["--pilot-per-domain", "2"]
    if soft:
        command += ["--rows", str(DATA / "train_rows.jsonl")]
    return command


def verify_collector_complete(directory, expected=None):
    directory = Path(directory)
    complete, manifest = read(directory / "COMPLETE"), read(directory / "manifest.json")
    require(complete.get("status") == "PASS" and manifest.get("status") == "complete", "Incomplete teacher outputs")
    require(expected is None or complete["n_records"] == manifest["n_records"] == expected, "Teacher sample coverage differs")
    require(complete["manifest_sha256"] == sha(directory / "manifest.json")
            and complete["probabilities_sha256"] == manifest["probabilities_sha256"] == sha(directory / "probabilities.jsonl")
            and manifest["run_config_sha256"] == sha(directory / "run_config.json")
            and manifest["stage_manifest_sha256"] == sha(directory / "stage_manifest.json"), "Teacher output seals changed")
    stages = read(directory / "stage_manifest.json")
    require(len(stages) == 3 * manifest["n_records"], "Teacher raw stage coverage differs")
    for name, digest in stages.items():
        require(Path(name).name == name and not (directory / "stages" / name).is_symlink()
                and sha(directory / "stages" / name) == digest, "Teacher raw stage changed")
    return manifest


def verify_completed_teacher_stage(config, stage, expected):
    directory = Path(config["out"]) / stage
    manifest = verify_collector_complete(directory, expected)
    saved = read(directory / "run_config.json")
    command = collector_command(config, stage=stage, pilot=stage == "teacher_ood_pilot")
    input_path = Path(command[command.index("--input") + 1])
    from collect_qwen35_option_probabilities import PROTOCOL
    require(manifest["input_sha256"] == saved["input_sha256"] == sha(input_path)
            and manifest["protocol"] == saved["protocol"] == PROTOCOL
            and saved["source_sha256"] in config["compatible_completed_collector_sources"]
            and saved["model_proof_sha256"] == sha(Path(config["out"]) / "teacher_model_inventory.json")
            and manifest["teacher_model"] == read(Path(config["out"]) / "teacher_model_inventory.json"),
            "Completed teacher stage identity changed")
    return manifest


def require_teacher_input_preflight(config):
    audit = read(config["teacher_soft_input_preflight"])
    require(audit.get("status") == "PASS" and audit.get("n_records") == 94294
            and audit.get("input_sha256") == sha(DATA / "teacher_inputs.jsonl")
            and audit.get("collector_source_sha256") == sha(ROOT / "scripts/collect_qwen35_option_probabilities.py")
            and audit.get("errors") == [], "Teacher input preflight is incomplete or stale")


def require_data_audit():
    require(DATA_AUDIT.is_file(), "Independent full-row data audit has not been produced")
    audit = read(DATA_AUDIT)
    require(audit.get("status") == "PASS"
            and audit.get("native_manifest_sha256") == sha(DATA / "manifest.json")
            and audit.get("rows_sha256") == sha(DATA / "train_rows.jsonl")
            and audit.get("teacher_inputs_sha256") == sha(DATA / "teacher_inputs.jsonl"),
            "Independent data audit is incomplete or no longer matches the exact training inputs")
    return audit


def acquire_teacher_resources(config, stack):
    from run_decider_latest_rating_ood import require_free_gpus
    out = Path(config["out"])
    while True:
        check_stop(out)
        done, evidence = training.previous_qwen_complete(config["previous_qwen_campaign"])
        if not done:
            status(out, "waiting_for_qwen3", **evidence)
            time.sleep(30)
            continue
        necessary = (out / "teacher_model_inventory.json", out / "teacher_ood_inputs_manifest.json", out / "teacher_ood_inputs.jsonl")
        if not all(path.is_file() for path in necessary):
            status(out, "waiting_for_cpu_teacher_preparation", missing=[str(p) for p in necessary if not p.is_file()])
            time.sleep(30)
            continue
        local = ExitStack()
        try:
            for name in ("kev_gpu0_7.lock", "decider_gpu5_6.lock"):
                handle = local.enter_context((ROOT / "logs/runs" / name).open("a"))
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            snapshot = require_free_gpus(DEVICES)
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", PORT))
        except (BlockingIOError, RuntimeError, OSError) as error:
            local.close()
            status(out, "waiting_for_teacher_gpus_or_port", reason=str(error))
            time.sleep(30)
            continue
        try:
            require(training.previous_qwen_complete(config["previous_qwen_campaign"])[0], "Prior Qwen completion changed")
            verify(config)
            inventory = read(necessary[0]); inputs = read(necessary[1])
            require(inventory.get("status") == "PASS" and inventory.get("repo") == config["teacher_repo"]
                    and inventory.get("revision") == config["teacher_revision"]
                    and Path(inventory["directory"]).resolve() == MODEL.resolve(), "Teacher model inventory differs")
            require(inventory.get("runtime_patch", {}).get("launcher_sha256")
                    == sha(ROOT / "scripts/serve_qwen35_local.py"), "Teacher runtime patch identity differs")
            require(inputs.get("status") == "PASS" and inputs.get("n_questions") == 16495
                    and inputs["input_sha256"] == sha(necessary[2]), "Teacher OOD export is not sealed")
            atomic(out / "teacher_gpu_handover.json", {"time": now(), "prior_qwen": evidence, "gpus": snapshot,
                   "teacher_inventory_sha256": sha(necessary[0]), "teacher_input_manifest_sha256": sha(necessary[1])})
        except BaseException:
            local.close()
            raise
        stack.enter_context(local)
        return


def wait_server(config, process):
    out = Path(config["out"])
    opener = build_opener(ProxyHandler({}))
    deadline = time.monotonic() + 1800
    while time.monotonic() < deadline:
        check_stop(out)
        require(process.poll() is None, f"Teacher server exited during startup: {process.returncode}")
        try:
            with opener.open(f"http://127.0.0.1:{PORT}/v1/models", timeout=5) as response:
                payload = json.load(response)
            require([row["id"] for row in payload["data"]] == [config["served_model_name"]], "Unexpected model on teacher port")
            atomic(out / "teacher_server_ready.json", {"time": now(), "models": payload})
            return
        except (OSError, TimeoutError):
            status(out, "starting_teacher_server", server_pid=process.pid)
            time.sleep(10)
    raise TimeoutError("Teacher server did not become ready within 30 minutes")


def verify_runtime_workers(config, server):
    """Verify the fix was installed in the API process and all owned TP workers."""
    worker_pids = []
    for path in Path("/proc").iterdir():
        if not path.name.isdigit():
            continue
        pid = int(path.name)
        try:
            if os.getpgid(pid) == server.pid and b"VLLM::Worker" in (path / "cmdline").read_bytes():
                worker_pids.append(pid)
        except (OSError, ProcessLookupError):
            continue
    require(len(worker_pids) == config["tensor_parallel_size"], "Cannot identify all owned TP workers")
    launcher = ROOT / "scripts/serve_qwen35_local.py"
    evidence = []
    for pid in [server.pid] + sorted(worker_pids):
        path = Path(config["runtime_patch_evidence_directory"]) / f"{pid}.json"
        item = read(path)
        require(item.get("status") == "PASS" and item.get("pid") == pid
                and item.get("patch_id") == "qwen35-vllm018-allowed-mask-v1"
                and item.get("launcher_sha256") == sha(launcher)
                and item.get("source_sha256") == "6e7cd9cd1bc83b39b987b00e72657026902661c183ec2d13798fa1b65f640a98"
                and item.get("entry_module") == ("__main__" if pid == server.pid else "__mp_main__"),
                "Teacher runtime patch is missing or differs in an owned process")
        evidence.append({"pid": pid, "evidence_path": str(path), "sha256": sha(path)})
    atomic(Path(config["out"]) / "runtime_patch_verified.json",
           {"status": "PASS", "time": now(), "server_pid": server.pid,
            "worker_pids": sorted(worker_pids), "processes": evidence})


def teacher_report_and_append(config):
    out = Path(config["out"])
    report = out / "teacher_ood"
    run_child(out, "teacher_ood_report", [config["teacher_python"], str(ROOT / "scripts/report_qwen35_teacher_ood.py"),
              "--out", str(report), "--input", str(out / "teacher_ood_inputs.jsonl")])
    audit = read(report / "independent_audit.json")
    require(audit.get("status") == "PASS" and audit.get("n_questions") == 16495
            and audit["report_sha256"] == sha(report / "report.md"), "Teacher OOD report audit did not pass")
    evidence = {str(report / name): sha(report / name) for name in ("COMPLETE", "manifest.json", "independent_audit.json", "metrics.json")}
    append_immutable_report(report / "report.md", "qwen35-teacher-hist50-20261001", "Qwen3.5-9B 教师：长历史三域测评",
                            evidence, out / "append_transactions/teacher_ood")


def teacher_stages(config):
    out = Path(config["out"])
    with ExitStack() as stack:
        acquire_teacher_resources(config, stack)
        command = server_command(config)
        with (out / "teacher_server.log").open("ab", buffering=0) as log:
            server = subprocess.Popen(command, cwd=ROOT, env=environment(gpu=True), stdin=subprocess.DEVNULL,
                                      stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            atomic(out / "teacher_server_launch.json", {"pid": server.pid, "argv": command, "time": now()})
            try:
                wait_server(config, server)
                verify_runtime_workers(config, server)
                for stage, pilot, expected in (("teacher_runtime_check", False, config["runtime_check_records"]),
                                               ("teacher_ood_pilot", True, 6), ("teacher_ood", False, 16495)):
                    if not (out / stage / "COMPLETE").exists():
                        run_child(out, stage, collector_command(config, stage=stage, pilot=pilot), server=server)
                    verify_completed_teacher_stage(config, stage, expected)
                teacher_report_and_append(config)
                while not (DATA / "COMPLETE").is_file() or not DATA_AUDIT.is_file():
                    check_stop(out)
                    require(server.poll() is None, "Teacher server stopped while waiting for soft data")
                    status(out, "waiting_for_training_data_and_independent_audit")
                    time.sleep(30)
                manifest = read(DATA / "manifest.json")
                require_data_audit()
                require(read(DATA / "COMPLETE")["manifest_sha256"] == sha(DATA / "manifest.json"), "Training cache seal changed")
                require(manifest["teacher_inputs"]["sha256"] == sha(DATA / "teacher_inputs.jsonl"), "Soft inference inputs changed")
                run_child(out, "teacher_soft", collector_command(config, stage="teacher_soft"), server=server)
                verify_collector_complete(out / "teacher_soft", manifest["phase_counts"]["soft"])
            finally:
                stop_child(server)
                atomic(out / "teacher_server_stopped.json", {"time": now(), "pid": server.pid, "returncode": server.poll()})
    atomic(out / "teacher_gpus_released.json", {"time": now(), "devices": list(DEVICES), "locks_released": True})


def prepare_training(config):
    """Called only after real teacher completion, never pre-approve future files."""
    out = Path(config["out"])
    verify(config)
    require((out / "teacher_gpus_released.json").is_file(), "Teacher GPU release is required before training preparation")
    require_data_audit()
    path = out / "training_campaign.json"
    if (out / "training_launch_ready.json").is_file():
        require(training.readiness(read(path), path)[0], "Previously frozen training readiness no longer matches")
        return path
    verify_collector_complete(out / "teacher_ood", 16495)
    data = read(DATA / "manifest.json")
    verify_collector_complete(out / "teacher_soft", data["phase_counts"]["soft"])
    audit = read(out / "teacher_ood/independent_audit.json")
    require(audit["status"] == "PASS" and audit["cache_manifest_sha256"] == training.OOD_SHA, "Teacher OOD audit changed")
    child = training.template()
    child.update(out=str(out), teacher_ood_directory=str(out / "teacher_ood"),
                 teacher_ood_audit=str(out / "teacher_ood/independent_audit.json"),
                 teacher_probabilities=str(out / "teacher_soft/probabilities.jsonl"),
                 teacher_manifest=str(out / "teacher_soft/manifest.json"),
                 data_directory=str(DATA), rows_file=str(DATA / "train_rows.jsonl"),
                 readiness_audit=str(out / "training_launch_ready.json"))
    if path.exists() and read(path) != child:
        require(not (out / "training/run_config.json").exists() and not (out / "training_launch_ready.json").exists(),
                "A frozen training campaign cannot be rewritten")
        backup = out / "training_campaign.preparation_template.json"
        require(not backup.exists() or read(backup) == read(path), "Unrecognized prior training config")
        if not backup.exists():
            atomic(backup, read(path))
    atomic(path, child)
    command = training.training_command(child, resume=False)
    # Replace torchrun with one CPU process; exact trainer contract validates
    # labels, native tokens, stratification, teacher distributions and original v8.
    command = [str(PYTHON), child["trainer"]] + command[command.index(child["trainer"]) + 1:] + ["--prepare-only"]
    run_child(out, "training_cpu_preflight", command)
    lines = (out / "training_cpu_preflight.log").read_text().splitlines()
    checks = [json.loads(line) for line in lines if line.startswith('{"status": "PASS"')]
    require(checks and checks[-1]["n_train"] == data["splits"]["train"]["n_questions"], "Trainer CPU preflight did not pass")
    atomic(out / "training_cpu_preflight.json", checks[-1])
    required = training.required_paths(child)
    frozen = {str(p.resolve()): sha(p) for p in required if p != Path(child["readiness_audit"])}
    extra = [out / "outer_campaign.json", out / "training_cpu_preflight.json", out / "teacher_model_inventory.json",
             out / "runtime_patch_verified.json", out / "teacher_runtime_check/COMPLETE",
             out / "teacher_runtime_check/manifest.json", out / "teacher_runtime_check/stage_manifest.json",
             out / "teacher_ood/stage_manifest.json", out / "teacher_soft/COMPLETE", out / "teacher_soft/stage_manifest.json",
             out / "teacher_ood/manifest.json", out / "teacher_ood/metrics.json", out / "teacher_ood/report.md",
             out / "append_transactions/teacher_ood/audit.json", DATA / "teacher_inputs.jsonl", DATA_AUDIT]
    extra += [DATA / item["file"] for item in data["splits"]["train"]["files"].values()]
    frozen.update({str(p.resolve()): sha(p) for p in extra})
    atomic(Path(child["readiness_audit"]), {"status": "PASS", "campaign_config_sha256": sha(path),
           "frozen_files_sha256": frozen, "created_after_teacher_and_native_data_completed": True,
           "trainer_preflight_sha256": sha(out / "training_cpu_preflight.json"), "time": now()})
    require(training.readiness(child, path)[0], "Final child readiness validation failed")
    return path


def run(config):
    out = Path(config["out"])
    verify(config)
    with (out / "outer_controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        atomic(out / "outer_controller_launch.json", {"pid": os.getpid(), "started_at": now(), "config_sha256": sha(out / "outer_campaign.json")})
        check_stop(out)
        require_teacher_input_preflight(config)
        if not (out / "teacher_gpus_released.json").is_file():
            teacher_stages(config)
        path = prepare_training(config)
        check_stop(out)
        run_child(out, "training_campaign", [str(PYTHON), str(ROOT / "scripts/run_decider_mixed_distill_campaign.py"),
                                             "--config", str(path), "--run"])
        require(read(out / "status.json").get("state") == "complete", "Child training campaign did not complete")
        atomic(out / "OUTER_COMPLETE", {"status": "PASS", "time": now(), "training_complete_sha256": sha(out / "COMPLETE")})
        status(out, "complete")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--prepare", action="store_true")
    modes.add_argument("--inspect", action="store_true")
    modes.add_argument("--run", action="store_true")
    args = parser.parse_args()
    require(args.out.resolve() == OUT, "This controller is isolated to its one new experiment directory")
    if args.prepare:
        config = prepare(args.out)
        print(json.dumps({"status": "PREPARED", "gpu_started": False, "config": config}, ensure_ascii=False))
        return
    config = read(args.out / "outer_campaign.json")
    verify(config)
    if args.inspect:
        done, evidence = training.previous_qwen_complete(config["previous_qwen_campaign"])
        print(json.dumps({"previous_qwen_complete": done, "previous_qwen": evidence,
                          "teacher_gpu_release_exists": (args.out / "teacher_gpus_released.json").exists(), "gpu_started": False}, ensure_ascii=False))
        return
    try:
        run(config)
    except BaseException as error:
        status(args.out, "stopped" if isinstance(error, (KeyboardInterrupt, InterruptedError)) else "failed", error=repr(error))
        raise


if __name__ == "__main__":
    def stop_signal(*_):
        global STOP
        STOP = True
    signal.signal(signal.SIGTERM, stop_signal)
    signal.signal(signal.SIGINT, stop_signal)
    main()
