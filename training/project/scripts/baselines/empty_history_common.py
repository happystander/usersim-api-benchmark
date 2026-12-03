"""Fixed two-policy empty-visible-history ablation; shared GT-free contracts."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
BASE=Path('/data3/lyq/usersim_baselines_20261022')
OUT=BASE/'runs/empty_history_ood_20261023'
DATA=OUT/'data';COMPILED=OUT/'native'
TOKENIZER=ROOT/'archives/l20_return_20261015/root/data/models/decider_2b_v8/tokenizer.json'
INPUTS=BASE/'runs/data/test/inputs.jsonl';READY=INPUTS.with_name('READY.json')
LABELS=INPUTS.with_name('labels.jsonl')
POLICIES=('sft4375','joint_rl4')
COUNTS={'kuairand':4000,'kuairec':4800,'mind':4000,'tenrec':2400,'amazon_movies':3510,'amazon_books':2985,'google_local_2021_new_york':10000}
N=31695;SEED=20261022;RESAMPLES=1000;MAX_LENGTH=8192
INPUT_SHA='4dcacb91def4b355bf01a98a1d40712bc3646aa89877cb45f5c803ceaddb6580'
TOKENIZER_SHA='06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523'
SCHEMA='usersim_empty_visible_history_two_policy_supplement_v1'
DATA_SCHEMA='usersim_empty_visible_history_inputs_v1'
CACHE_SCHEMA='usersim_empty_visible_history_native_compilation_v1'
RUN_SCHEMA='native_decider_empty_visible_history_two_policy_v1'
RECORD_SCHEMA='conditional_empty_visible_history_prediction_v1'
BASE_SHA='49ca58057fd0cc34a70ffdbf5b8353659868a551fdcf1d3c395693041db1d588'
ADAPTER_SHAS={'sft4375':'74e66777775fc1b3c811a7564dc46b6481170b6c3075392576d78d5e473051be','joint_rl4':'94cad9a662e6dd5225d3cde8d85d32f3e25a0bb4e28e464be6538681a9d59014'}
OWN_NAMES=('empty_history_common.py','compile_empty_history_usersim.py','empty_history_decider_adapter.py','score_empty_history_usersim.py','prepare_empty_history_campaign.py')
FROZEN_NAMES=('compile_native_source_test.py','prepare_benchmark.py','recovery_consumer_runtime.py','native_decider_adapter.py','native_decider_adapter_v2.py','native_decider_adapter_v3.py','metrics.py','compare_baselines.py','proper_score_comparison.py','run_campaign_v2.py','append_external_report.py')
FULL_REF_PINS={'sft4375':{'run_config.json':'bead2fc8f7bd5f0a1c6a383e448c7992473127dbc3d4101bb4da6e1c1074d05e','predictions.jsonl':'729bba5f952a71386cbff2ba725dc2fca542b5d7e9232bcb4a1a44e42ea6752b'},'joint_rl4':{'run_config.json':'982778600008205a1efa9e7255c88aaa0ec4b89cc7ca234fd234899711f12f88','predictions.jsonl':'d63e7ede801a4bfcd2ff75dd9378a37b9ce0a4e78b283fd88642fbcbb01f562d'}}
FIELDS={'row_uid','id','domain','dataset','task','user_id','question','options','option_values','ordered','context_prefix','history_lines','target_item','metadata_sanitized'}
FORBIDDEN={'gold','golds','label','labels','label_index','answer_index','ground_truth','target_rating','target_feedback','_provenance'}
BOUNDARIES=(
 'Only fixed SFT4375 and jointRL4 checkpoints are evaluated on all31695 rows. This is empty-history input ablation, not a retrained target-only model or an individual causal-personalization experiment.',
 'UID/task/options/option values/target metadata/context prefix/question are unchanged; only visible historical interaction lines and history-derived audit metadata are removed. User IDs remain grouping metadata and are never added to the native prompt.',
 'Same released tokenizer, separate Context+question suffix encoding, native slot/collate, five GT-free forward fields, bf16 native model and T1 option softmax. Native cap8192 enforced; an overflowing row fails the whole build, never silently truncates target data or drops rows.',
 'Only the same two policies\' sealed full-history31695 results are paired references. All arms/cohorts remain fixed; no result selects a checkpoint, condition or subset.',
 'Three rating cohorts used historical>=50 selection; the four behavior cohorts are not all>=50. Frozen visible history is not the complete raw history. Balanced OOD scores characterize this sampled benchmark, not population probability calibration.',
 'Expected Pearson/Spearman use actual task option values; ordered watch bins remain indices. Paired whole-user CI is pointwise with no multiplicity correction; domain-local user clustering is not cross-domain pooling.',
 'Historical test inspection and public-pretraining exposure limitations of the original six-scope report remain. Emptying context can cause prompt/distribution shift; a performance difference alone is not proof of causal individualized simulation.')
def require(value,message):
 if not value:raise ValueError(message)
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for block in iter(lambda:f.read(4<<20),b''):h.update(block)
 return h.hexdigest()
def jhash(value):return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def read(path):return json.loads(Path(path).read_text())
def atomic(path,value):
 from compile_native_source_test import atomic as save
 save(path,value)
def stable(path,value):
 p=Path(path)
 if p.exists():require(read(p)==value,'Immutable empty-history artifact changed: '+str(p))
 else:atomic(p,value)
def sources():
 paths=[ROOT/'scripts/baselines'/n for n in (*OWN_NAMES,*FROZEN_NAMES)]
 paths += [ROOT/'scripts/evaluate_decider_benchmarks.py',ROOT/'scripts/append_mixed_experiment_report.py',ROOT/'src/decider_usersim/runtime.py',ROOT/'vendor/decider/decider/model.py',ROOT/'vendor/decider/decider/prompt.py']
 return {str(p):sha(p) for p in paths}
def reject_gt(value):
 if isinstance(value,dict):
  require(not FORBIDDEN.intersection(value),'GT or provenance field in empty-history inference input')
  for x in value.values():reject_gt(x)
 elif isinstance(value,list):
  for x in value:reject_gt(x)
def verify_sources(mapping):
 for p,h in mapping.items():require(sha(p)==h,'Changed empty-history source: '+p)
def fixed_model(policy):
 require(policy in POLICIES,'Only fixed SFT4375/jointRL4 policies are declared')
 return dict(policy=policy,base_model_sha256=BASE_SHA,adapter_sha256=ADAPTER_SHAS[policy])
