# Proposed V3 hardware continuation

This is an isolated CPU prototype. It is not connected to the running V2 queue,
has no training CLI, and has not executed a GPU task. It changes the execution
location and records a new hardware binding; it does not define another RL arm.

The smallest honest continuation uses a new output root. The existing checkpoint
is copied as an **adopted historical input**, with every file and symlink exactly
preserved. Its adapter, `run_config.json`, `COMPLETE`, optimizer, scheduler and
rank RNG remain the original bytes. Its old `out`/GPU fields describe where that
historical state was made; they are not rewritten to imply it trained on a new
card. The old run root, checkpoint, latest pointer and source stay untouched.

The new root has its own `run_config.json` and copies of the original scientific
source closure. Its config records the actual new output path and the new
physical GPU labels, plus a separately versioned `transport_execution` field.
Plan, driver and target config bytes are also archived in
`transport_provenance/` with a content-hashed seal, so future audit does not rely
on whatever driver happens to be installed later.

Only these three config keys can differ:

| Key | Operational meaning |
|---|---|
| `out` | New, independent continuation output root |
| `physical_gpus` | Truthful ordered CVD labels for the same two logical ranks |
| `transport_execution` | Versioned driver, immutable origin and target binding lineage |

Every other key must compare exactly, including world size2/global batch48,
microbatch budgets, model/model lock/SFT reference, data and source identities,
option/sample weighting, objective, ABC schedule, epochs/updates, LR/warmup and
epoch4 restart, seed, package versions and precision. Unknown changes are
rejected. This is stronger than removing three keys from arbitrary dictionaries:
the saved config must be the exact plan-bound origin config or the exact current
segment, and the current config must be the exact source-bound target config.
The origin names one checkpoint with its COMPLETE/config/adapter/trainer-state
hashes and complete cursor, never a mutable `latest` pointer.

The prototype imports the frozen trainer. A scoped parent proxy overrides only
its `frozen_config` comparison. A `prepare` wrapper appends the declared transport
metadata only after the unmodified prepare returns exactly the target config and
visible-device labels. The original `main`, model loading, loss, gradient,
microbatch/global-batch partition, AdamW, scheduler, checkpoint and RNG functions
retain their original function identities and source hashes.

Before a later production release, the target binding must come from real fresh
NVML admission and exact CUDA rank/index/UUID evidence, with node/boot and any
namespace UID mapping recorded. The present labels0/1 and UUIDs are explicitly
mocked **CPU fixtures**, with empty real CVD and no observed hardware binding.
`transport_execution` marks them ineligible for production. The driver rejects
production validation of every such fixture, even though the original schema's
`production_result_eligible` field is preserved for exact comparison.

The original checkpoint validator with `config=None` verifies its known recipe,
source and hashes but does not validate a new extra transport field. Consequently
the original evaluator alone is insufficient for new transport lineage. A new
lineage verifier must validate the sealed plan/driver/current config, then call
the original model/checkpoint verifier. It must compare recorded training
topology, rather than rerunning training prepare with an evaluation job's CVD:
a one-card evaluation does not change the checkpoint's two-rank training history.
The prototype's lineage comparison is independent of the evaluator's CVD and is
tested with a different single-card label without querying that card.

CPU checks use the real production no-RHFC epoch1 checkpoint: step2590,
124,316 questions, next_batch0, LR phase`abc`. They verify the full adopted tree,
original resume validation through the explicit comparison, all372 Adam tensor
states and scheduler state. Two copies apply the same deterministic synthetic
gradients to verify the next CPU optimizer/scheduler states match exactly.
These are synthetic parameters from real moment shapes, not a replay of the2B
backbone or a real recommendation training batch. Each logical rank's Python,
NumPy and CPU-Torch RNG next draws match; CUDA RNG bytes remain opaque and are
only fingerprinted. An actual objective/gradient fixture also compares the
unchanged function outputs exactly.

Production is still gated on independent review and real GPU resume smoke. The
clean short smoke uses the existing genuine smoke4 checkpoint and resumes to6,
preserving `cfg.smoke=true` and its optimizer/RNG. It must never be mistaken for
the production2590 lineage. A separate2590 restore can use the original
already-completed-epoch return path to verify loading/state restoration without
claiming new updates. Adding `--smoke` to the production origin would alter a
fourth config key and is rejected. A production continuation requiring a
bounded stop must use the original complete-update stop mechanism, rather than
silently changing the configured training budget.

Hardware, GPU architecture and kernels can affect floating-point trajectories.
Unchanged algorithm/state does not promise bit-identical full GPU training across
different devices. The required GPU smoke must establish correct adapter,
optimizer/scheduler, logical-rank CUDA RNG and backward restoration before any
production queue can use this candidate. Existing V1/V2 execution stays intact
until a separately reviewed deployment explicitly enables that path.

Run the CPU tests with the frozen venv and empty CVD:

```sh
CUDA_VISIBLE_DEVICES='' PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  /data2/lyq/laya_usersim/laya_usersim/.venv-decider/bin/python -B -m unittest -v test_transport_resume_driver.py
```

The tests create a temporary adopted copy under this directory, write durable
CPU observations, and remove that temporary copy. Persistent prototype bootstrap
is available only through the explicitly named `prepare-cpu-fixture` command;
the resulting input/config is not a new trained checkpoint or a paper result.
