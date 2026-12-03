# V3 hardware continuation: CPU prototype

**CPU preparation passed; no GPU training, production release, or V2 queue
integration has occurred.** Original project, V1/V2 source, old run configs and
checkpoints remain unchanged.

- Driver SHA: `97173df4c0545d705e84f740a7af02da5c4e21c3042ede601c703aabbe91f3df`
- Tests: 11 author checks + 5 independent scientific checks passed.
- Decision: use an independent continuation root and adopt the old checkpoint's
  original bytes. Only `out`, `physical_gpus`, and `transport_execution` can
  differ; saved/current must match the exact plan-bound identities.
- Real step2590 evidence: complete adopted tree unchanged; all372 Adam tensor
  states and scheduler restored; identical synthetic CPU updates; both logical
  ranks' CPU RNG next draws equal. CUDA RNG bytes were preserved and hashed,
  never restored on GPU. The2B backbone was not loaded.
- Numerical checks: unchanged core function identities, four arms' loss and
  gradient equivalence, two-rank/global-weight gradient equivalence, and both LR
  phases. These are verification fixtures, not benchmark results.

`READY.json` seals the evidence. `CPU_EVIDENCE_PASS.json` holds the real-state
audit; `review/REVIEW.json` records independent approval of the CPU prototype.
Temporary checkpoint fixtures were removed after testing.

The original `config=None` checkpoint validator accepts extra transport metadata
without checking its lineage. A production evaluator must add a pure sealed
lineage check around the original validator. It must preserve the checkpoint's
recorded two-rank training history when inference uses one card. The current
prototype rejects all CPU fixtures for production.

The next stage needs fresh physical CVD/rank-to-UUID/node/namespace evidence,
then a genuine two-rank resume smoke from the existing smoke4 checkpoint to6,
keeping that nonproduction lineage separate from production2590. A separate2590
load/state-restore check can return at its already completed epoch boundary.
Only after adapter, Adam/scheduler, logical-rank CUDA RNG and backward proofs
pass should a reviewed production driver, lineage-aware evaluator and executor
be integrated. The running V2 remains untouched meanwhile.

See `OPERATIONAL_ADDENDUM.md` for the exact comparison and provenance protocol.
