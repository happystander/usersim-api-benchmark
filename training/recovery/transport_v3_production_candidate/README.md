# Production continuation candidate revision2 — not released

This directory is a local, unconnected candidate. It does not start a controller,
query GPUs, or modify the live queue. CPU tests are not production evidence.
Revision1 (`production`1fbd / `gates`cbb6) is withdrawn and preserved under
`versions/rev1_1fbd_cbb6_WITHDRAWN`. It must never be executed. Revision2 finalizes
REQUEST environment bytes before the original transport binding is sealed and
binds admission/rank/publication to the exact stage, epoch, full launch argv and
environment. A fresh admission from another epoch or command is rejected.

The only allowed migration is the original `no_rhfc` step2590 (two logical ranks,
saved physical6/7) to the same original claim's ordered physical4/5 UUIDs. A new
actual training directory receives a complete physical copy of the original
checkpoint tree, including the relative training-state symlinks and their bytes.
The original checkpoint/config/COMPLETE and old train root remain unchanged.

Only `out`, `physical_gpus`, and `transport_execution` differ. The original
trainer `main`, loss, DDP reduction, batching, optimizer, scheduler, LR budget,
four-epoch configuration, RNG restoration and save code retain their function
identities. `stop_after_epoch` is the original runtime control. The saved cursor
starts epoch2 at batch0/update2590, with all372 Adam tensor states and both logical
rank RNG states preserved. The preparation code never loads the2B backbone.

Before production, the root operator must register both actual owned-allocation
diagnostics (`smoke4-to6` and `restore2590-only`), each with natural torchrun EXIT0,
two real rank returns, complete hashes, and an independently verified terminal
subtree. The diagnostics remain nonpaper and cannot initialize production.
Registry source/boot/packages/orderedUUID/world2/global48/original checkpoint pins
must match the candidate. Historical diagnostics have no arbitrary age expiry.

At the natural globalepoch1/migration boundary, the old controller, GPU children,
and recovered observer must terminate/quiesce. A fresh root handover is required
for a new controller. The caller acquires and continuously retains both existing
`campaign/controller.lock` and `recovery_20261202/auto_handoff_v2/node_claim.lock`.
`bind_locked_controller` verifies their real PID/startticks/UID/inode/FD/flock
evidence. Initial handover must be within240s. Each epoch independently obtains
fresh original NVML admission and the source-pinned CUDA UUID guard (within240s).
No new idle window is invented. Releasing a lock or changing controller lifecycle,
source, environment, boot or UUID requires a new real handover.

The opt-in `ProductionContinuation` handler diverts only noRHFC epochs2–4.
It delegates other arms, noRHFC epoch1, evaluation and report aggregation to the
original transport controller. It is deliberately not attached to the live
controller here. A future reviewed foreground entry may construct it after all
gates pass; there is no production-controller launch CLI in this candidate.

The actual endpoint first passes the original production validator, full epoch
cursor, two natural rank returns and the original wrapper's natural EXIT0.
Only then can a whole checkpoint directory alias be published at the old logical
endpoint. Existing paths are never replaced. Real report directories remain at
their original locations. Stable lineage lives in `cfg.transport_execution` and
is transitively bound by the original checkpoint config/COMPLETE and original
report checkpoint/EXIT seals. No extra payload is added to the original exact
checkpoint file set, and no existing report seal is rewritten. The handler also
rechecks alias provenance before evaluation/report use.

`prepare` only writes a candidate plan; missing registration/diagnostics/admission
always blocks `rank`. The target out must be a new independent directory:

```sh
CUDA_VISIBLE_DEVICES='' /data2/lyq/laya_usersim/laya_usersim/.venv-decider/bin/python -B production.py prepare \
  --target-out /data3/lyq/decider_component_ablations_20261201/continuations/no_rhfc_owned45/train \
  --plan /data3/lyq/decider_component_ablations_20261201/recovery_20261202/transport_v3_production_candidate/CANDIDATE_PLAN.rev2.json
```

Do not execute `rank` without the independently reviewed real-GPU evidence and
root registration. No such evidence is produced by this directory's CPU tests.
