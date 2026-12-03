# Same-allocation diagnostic handover candidate

CPU candidate only. No GPU, remote, background or live-queue action has run.
Original ec197 diagnostic,9717 prototype,611 V2 and scientific source stay intact.

This version adds one provenance branch: the already acquired **local4/5**
allocation `2d45bfdfe342e8434ccd4993`, acquired2026-12-03 09:20 from six idle
observations over600.0077s. It is not a new idle window. Original rows and their
timestamps are never rewritten. Hardware is restricted to these ordered UUIDs:

| Logical rank | Physical GPU | UUID |
|---|---:|---|
| 0 | 4 | GPU-8d60af44-36ce-89f9-57bb-28e79e8d6773 |
| 1 | 5 | GPU-6ebb6041-cc30-5643-e61a-5ef7844858c7 |

The original ec197 fresh-idle CLI retains its six-observation/600s/freshness
rules. This new executable entry accepts only the fixed local owned allocation;
the copied fresh validator is available only for CPU compatibility regression.
The new branch is available only after **all four epoch1 reports and the global
epoch1 summary seal**, then the natural no-RHFC epoch2
`MIGRATION_REQUIRED` boundary. The remaining three epoch1 arms are allowed to
finish first; this candidate does not interrupt them.

The owned branch requires:

- Exact pinned original611 REQUEST, NVML and CUDA-UUID receipts; original600s
  qualification is checked at its original acquisition time. Same host/boot and
  ordered UUIDs are required.
- Complete epoch1 report hashes and their bound natural producer exits, plus
  every current-allocation stage identity. The expected transport-only migration
  exit is accepted as an orchestration boundary, not a new training result.
- A root-certified full owned-tree terminal proof, covering controller2994388,
  wrapper2994010, all current producers/descendants and the **recovered observer
 3333633/start94034359**. Dead old167683 is insufficient. The independent idle
  watcher40366 is not part of the GPU job to stop.
- A fresh root handover certificate, at most240s old, binding this still-owned,
  unreleased allocation, its original claim, complete epoch1 seal, tree proof,
  actual UUIDs, boot, candidate source and exact diagnostic mode.
- Shared V1 claim, original controller and V2 node-launch locks, followed by fresh
  strict NVML with no foreign compute and an exact context-free CUDA UUID guard.
  There is no fake reservation. A foreign client blocks the handover; it is never
  stopped. Loss of custody or unknown termination requires review/new acquisition.

No new600s wait is imposed on this same explicit allocation handover. New devices,
a different boot, stale handover or a fabricated fresh-idle timestamp are rejected.

Commands use the canonical venv:

```sh
CUDA_VISIBLE_DEVICES='' /data2/lyq/laya_usersim/laya_usersim/.venv-decider/bin/python -B diagnostic.py prepare
/data2/lyq/laya_usersim/laya_usersim/.venv-decider/bin/python -B diagnostic.py \
  run-diagnostic --mode smoke4-to6 --claim ACTUAL_OWNED_CLAIM.json --out NEW_DIAGNOSTIC_ROOT
```

The only modes remain `smoke4-to6` and `restore2590-only`; the latter restores
model, Adam, LR and rank CUDA RNG and returns without a production update.
Origins are the two original hard-pinned checkpoints, never diagnostic outputs.
All products remain nonpaper and forbidden as production-continuation origins.

`OWNED_CLAIM_TEMPLATE_NOT_AUTHORIZED.json` documents the new schema. It cannot
execute until genuine boundary/tree/root-handover evidence replaces its missing
hashes and its explicit fixture flag. The original historical rows must remain
byte-for-byte semantically identical to the pinned original REQUEST.

Root input-tree certificate uses `decider_owned_gpu_tree_terminal_v1`,
`PASS_OWNED_TREE_TERMINAL`, initial controller source b031, allocation/host/boot,
unique PID/UID/start identities, `root_verified=true`, `fixture_only=false`,
`all_owned_descendants_enumerated=true`, `supervisor_and_ranks_exited=true`, and
an absolute evidence-path→SHA map. All listed identities are checked exited or
reused by another lifetime; UNKNOWN blocks execution. Include any prior
diagnostic descendants of this allocation when handing it to a second mode.

`DIAGNOSTIC_COMPLETE.json` uses schema
`decider_two_rank_transport_diagnostic_owned_handover_v1`. It indexes source/spec,
binding, natural supervisor exit and both actual rank return identities, plus
origin/allocation/epoch1 and static environment/source evidence. It deliberately
sets `requires_root_tree_terminal=true` and `owned_tree_terminal_proven=false`.
Root must separately certify `out/OWNED_TREE_TERMINAL.json` after the whole
diagnostic tree exits, binding the exact COMPLETE SHA, supervisor and both ranks.
Production's root registry must pin both documents for both modes.

The complete-file index is relative filename→SHA and includes
`LAUNCH_SPEC.json`, `run_config.json`, `REQUEST.json`, `BINDING.json`,
`NVML.json`, `NVML.raw.xml`, `UUID.stdout.json`, `EXIT.json`, both
`RANK_EXIT*.json`, both `DIAGNOSTIC_RANK*.json`, and `DIAGNOSTIC_SOURCE.py`.
`static_identity.original_source_sha256` is the original project-relative
source→SHA dictionary; `driver_source_pins` maps names to absolute path/SHA
objects. The static diagnostic has no arbitrary age expiry while source,
packages, boot, UUIDs, world2 and origin remain unchanged. A new dynamic root
handover and actual hardware admission remain fresh for each execution.

**V2 remains quiescent until the entire owned diagnostic tree has a proven
terminal state.** Inherited locks cover the supervisor, not every close_fds
descendant. Private UNCERTAIN blocks another candidate attempt but does not
automatically block original V2. Never restart V2 or retry on an unknown tree.
This code is not a production training driver and is not attached to the queue.
