# Two-rank GPU diagnostic candidate

**CPU prepared only. No GPU diagnostic, production training, background service,
remote connection, or V2 integration has been executed by this candidate.**

The default command performs real canonical Torch/trainer imports, checks both
fixed historical origins, validates the original argument branches, and writes
`PREPARED.json` plus an explicitly unauthorized claim template:

```sh
CUDA_VISIBLE_DEVICES='' PYTHONNOUSERSITE=1 \
  /data2/lyq/laya_usersim/laya_usersim/.venv-decider/bin/python -B diagnostic.py prepare --out CPU_PREPARE_DIR
```

There are only two execution modes:

| Mode | Origin | Permitted behavior |
|---|---|---|
| `smoke4-to6` | Pinned genuine smoke step4 | Restore full state and commit exactly two further updates; preserve `smoke=true` |
| `restore2590-only` | Pinned genuine production step2590 | Restore model/reference, Adam, LR state, DDP and logical-rank CUDA RNG; return at its already completed epoch1 boundary without an update |

The foreground invocation, **after actual exclusive idle handoff**, is:

```sh
/data2/lyq/laya_usersim/laya_usersim/.venv-decider/bin/python -B diagnostic.py \
  run-diagnostic --mode smoke4-to6 --claim ACTUAL_CERTIFIED_CLAIM.json --out NEW_INDEPENDENT_DIR
```

`restore2590-only` uses its own explicitly mode-bound claim and output root.
There is no production training CLI, and diagnostic weights cannot be selected
as origins: only the two hard-pinned original paths/seals/configs are accepted.
All new products are nonpaper/nonproduction; the unchanged historical adopted
input remains identified as historical input, not new training.

Run requires all of the following before any model GPU operation:

1. A new immutable snapshot of the registered watcher demonstrating at least600
   sampled idle seconds, six observations and a fresh observation within240s.
   The watcher PROCESS/source pins and protocol are checked.
2. An explicit root handoff receipt certifying the exact snapshot SHA, ordered
   window IDs, claim ID, suspended V2 consumer and absence of an owned GPU job.
   CPU fixtures use different, non-executable flags/statuses and are rejected by
   the real CLI and internal rank path.
3. Exact source, accepted-node CPU mirror and namespace proofs. A800 must run
   through the existing pinned canonical namespace entry; UID0/host1021 is
   recorded truthfully. Both GPUs remain the two original logical ranks.
4. Exclusive original-controller and V2-node-launch locks, a fresh disk budget
   check, strict exact-device NVML admission with raw XML retained, then the
   context-free exact rank/index/UUID guard. The internal rank verifies the
   actual stored claim, source, NVML/raw/UUID hashes, complete binding dictionary,
   namespace context and real CVD against the live launch parent's receipt.

The registered watcher and root handoff are evidence inputs; this program adds
no polling, allocation daemon, reservation or foreign-process termination.
Source files for both watcher and probe, their original PROCESS receipt, and the
immutable claim snapshot must be available on the target node.

The root certificate under `exclusive_handoff` must contain:

```json
{
  "status": "PASS_DIAGNOSTIC_EXCLUSIVE_HANDOFF",
  "at": "CURRENT_ISO_TIME",
  "claim_id": "EXACT_CLAIM_ID",
  "V2_consumer_suspended": true,
  "owned_GPU_job_active": false,
  "registered_watcher_sha256": "EXACT_PROCESS_RECEIPT_SHA",
  "certified_eligibility_sha256": "EXACT_IMMUTABLE_SNAPSHOT_SHA",
  "certified_window_ids": ["FIRST_ORDERED_WINDOW", "SECOND_ORDERED_WINDOW"],
  "actual_watcher_snapshot_certified": true,
  "consumer_hostname": "ACTUAL_MASTER_HOST",
  "consumer_identity": {"pid": 0, "uid": 0, "start_ticks": 0}
}
```

The root fills actual verified values, not the placeholders above. If the master
is on the same host, its identity is checked as exited; unknown/live identities
fail closed. The receipt must be fresh. Creating a JSON document alone does not
establish a real idle window; the root must certify the actual watcher evidence.

The original numerical main and functions remain unchanged. A config proxy
accepts only the exact bound origin/current dictionaries; only `out`, actual
`physical_gpus`, and `transport_execution` differ. The new root adopts input
bytes unchanged, archives original source, and seals diagnostic source/spec.
A read-only return-frame observer records real optimizer/scheduler/RNG digests;
natural rank return and mode-specific checkpoint/backward checks are required
before `DIAGNOSTIC_COMPLETE.json` can exist.

**V2 must remain quiescent until the entire owned process tree is proven
terminated, including after a failure.** Inherited lock FDs protect the torchrun
supervisor's lifetime; workers may close FDs. If the supervisor dies while a rank
survives, those locks can disappear. The candidate's private `ACTIVE_JOB.json` /
`DIAGNOSTIC_UNCERTAIN.json` block another candidate attempt, but original V2 does
not read them. They do not automatically prevent restarting V2. A root operator
must verify all owned ranks/supervisor by PID, UID and start ticks, using the
unique launch-spec path and the same namespace view when applicable, before
restarting V2. Unproven termination is UNKNOWN, never an exit.

On interruption, only a verified own new-session process group may receive
SIGTERM. Its supervisor exit alone is not reported as proof that every rank
terminated; uncertainty persists and requires manual review. No automatic retry,
foreign kill, or production continuation is available.

CPU branch tests use real Torch/trainer/metadata and hypothetical CVD fixtures;
they cannot replace a future actual two-rank GPU diagnostic. The isolated V3 CPU
prototype9717, original science, old configs/checkpoints, and running V2 source
remain unchanged.
