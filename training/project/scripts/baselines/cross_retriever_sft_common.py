"""Fixed, metadata-pinned inputs for the independent SFT reranking supplement."""
from __future__ import annotations
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
BASE = Path('/data3/lyq/usersim_baselines_20261022')
OUT = BASE/'runs/cross_retriever_sft_supplement_20261023'
PLAN = BASE/'runs/campaign/cross_retriever_sft_plan_20261023.json'
SCHEMA = 'cross_retriever_sft4375_same_pool_supplement_v1'
DOMAINS = {'amazon_industrial':4533,'amazon_games':6142,'amazon_office':4866}
USERS = {'amazon_industrial':1987,'amazon_games':2122,'amazon_office':2024}
RETRIEVERS = ('sasrec','caser','gru4rec','hstu','letter')
MODEL = ROOT/'archives/l20_return_20261015/root/data/models/decider_2b_v8'
MODEL_LOCK = ROOT/'archives/l20_return_20261015/root/configs/decider_model_lock.json'
ADAPTER = ROOT/'archives/l20_return_20261015/root/runs/decider_joint_sft210k_then_rl50k_20261007/sft/checkpoints/step_00004375'
BASE_SHA = '49ca58057fd0cc34a70ffdbf5b8353659868a551fdcf1d3c395693041db1d588'
SFT_SHA = '74e66777775fc1b3c811a7564dc46b6481170b6c3075392576d78d5e473051be'
JOINT_SHA = '94cad9a662e6dd5225d3cde8d85d32f3e25a0bb4e28e464be6538681a9d59014'
TOKENIZER_SHA = '06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523'
SFT_FILES = {'adapter_model.safetensors':SFT_SHA,
 'adapter_config.json':'fa4ef396ebdc03806418d12b43237170db62de96cc0132ae7203a3d155fcf5ae',
 'run_config.json':'589d034f3f9ee6d1eac010f3f67aa51ce1642f69476a069433b227def28feac0',
 'progress.json':'ee3569e423dbe602035377a8f4cacb9fed25433384cf364e5b33c932629b9c48',
 'COMPLETE':'e4b94d5cdf17817fa96cbbc72f306d1ce3e2ba7710490daba93a2361fd9163eb'}
RAW_SUFFIXES = {'.jsonl','.bin','.npy','.npz','.pt','.pth','.safetensors'}
FILES = {'tokens','token_offsets','lengths','slots','nopts','records'}
NEW_SOURCES = ('scripts/baselines/cross_retriever_sft_common.py',
 'scripts/baselines/cross_retriever_sft.py','scripts/baselines/prepare_cross_retriever_sft_campaign.py')
FROZEN_SOURCES = ('scripts/baselines/native_decider_adapter.py','scripts/baselines/native_decider_adapter_v2.py',
 'scripts/baselines/native_decider_adapter_v3.py','scripts/baselines/run_campaign.py','scripts/baselines/run_campaign_v2.py',
 'scripts/evaluate_decider_benchmarks.py','scripts/evaluate_decider_amazon_natural_rerank.py',
 'scripts/evaluate_sidreasoner_tiger_prior_c_extension.py','scripts/evaluate_sidreasoner_joint_rl.py',
 'scripts/evaluate_sidreasoner_tiger_prior.py','scripts/evaluate_sidreasoner_domain_rl_rank_curriculum.py',
 'src/decider_usersim/amazon_natural_rerank.py','src/decider_usersim/sidreasoner_sasrec_transfer_rerank.py',
 'src/decider_usersim/sidreasoner_multi_retriever_rerank.py','src/decider_usersim/runtime.py',
 'vendor/decider/decider/model.py','vendor/decider/decider/prompt.py','vendor/decider/decider/systemone.py')


def require(ok,message):
    if not ok:raise ValueError(message)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(4<<20),b''):h.update(block)
    return h.hexdigest()


def read(path):return json.loads(Path(path).read_text())
def jhash(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def stable(path,obj):
    path=Path(path);text=obj if isinstance(obj,str) else json.dumps(obj,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n'
    if path.exists():require(path.read_text()==text,'Immutable supplement artifact changed: '+str(path));return
    path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_name(path.name+'.tmp.'+str(os.getpid()));temp.write_text(text);temp.replace(path)


def private_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def native_engine():return private_module('_cross_sft_private_native_v3',ROOT/'scripts/baselines/native_decider_adapter_v3.py')
def source_identity():return {str(ROOT/p):sha(ROOT/p) for p in (*FROZEN_SOURCES,*NEW_SOURCES)}
def cohort_key(retriever,domain,variant):return retriever+'__'+domain+'__'+variant


def native_path(retriever,domain,variant):
    if retriever=='sasrec':return ROOT/'runs/sidreasoner_sasrec_tiger_rl_transfer_20261020/native'/domain/variant/'test'
    if retriever=='letter':return ROOT/'runs/sidreasoner_letter_collision_v2_20261020/native/letter'/domain/variant/'test'
    return ROOT/'runs/sidreasoner_multi_retriever_transfer_20261020/native'/retriever/domain/variant/'test'


def metadata_cohorts():
    """No raw files or weights: bind the exact already-consumed 30 pools."""
    result=[]
    for retriever in RETRIEVERS:
        for domain,n in DOMAINS.items():
            for variant in ('A','C'):
                directory=native_path(retriever,domain,variant);manifest=read(directory/'manifest.json');seal=read(directory/'COMPLETE')
                labels=Path(str(directory).replace('/native/','/labels/'));lm=read(labels/'manifest.json');ls=read(labels/'COMPLETE')
                joint=ROOT/'runs/sidreasoner_joint_rl4_20261021_v2/eval/epoch4/exact_item'/retriever/domain/variant/'test'
                cfg=read(joint/'run_config.json');done=read(joint/'COMPLETE')
                transfer='sidreasoner_sasrec_exact_item_transfer_native_v1' if retriever=='sasrec' else 'sidreasoner_multi_retriever_exact_item_transfer_native_v1'
                label_schema='sidreasoner_sasrec_exact_item_transfer_labels_v1' if retriever=='sasrec' else 'sidreasoner_multi_retriever_exact_item_transfer_labels_v1'
                require(manifest['schema']=='amazon_natural_candidate_rerank_native_v1' and manifest['transfer_schema']==transfer and
                    manifest['candidate_unit']=='exact_catalog_item' and manifest['domain']==domain and manifest['rank_hint_variant']==variant and
                    manifest['retrieval_model']==('SASRec' if retriever=='sasrec' else retriever) and
                    manifest['split']=='test' and manifest['full_official_split'] is True and manifest['n_questions']==n and
                    manifest['requested_k']==10 and manifest['max_length']==10000 and set(manifest['files'])==FILES and
                    manifest['tokenizer_files_sha256']['tokenizer.json']==TOKENIZER_SHA,'Wrong exact-item native pool')
                require(seal['status']==ls['status']==done['status']=='PASS' and seal['manifest_sha256']==sha(directory/'manifest.json')==
                    lm['native_manifest_sha256']==cfg['data_manifest_sha256'] and lm['schema']==label_schema and lm['n_questions']==n and
                    ls['manifest_sha256']==sha(labels/'manifest.json') and cfg['n_questions']==done['n_questions']==n and
                    Path(cfg['data']).resolve()==directory.resolve() and cfg['data_complete_sha256']==sha(directory/'COMPLETE') and
                    cfg['schema']=='sidreasoner_joint_rl_probability_rerank_v1' and cfg['protocol']=='exact_item' and cfg['retriever']==retriever and
                    cfg['domain']==domain and cfg['variant']==variant and cfg['training_scope']=='joint_three_domains' and cfg['epoch']==4 and
                    cfg['adapter']['files_sha256']['adapter_model.safetensors']==JOINT_SHA and cfg['base']['files_sha256']['model.safetensors']==BASE_SHA,
                    'Existing joint/label/native manifest identity differs')
                evidence={str(p):sha(p) for p in (directory/'manifest.json',directory/'COMPLETE',labels/'manifest.json',labels/'COMPLETE',joint/'run_config.json',joint/'COMPLETE')}
                result.append(dict(key=cohort_key(retriever,domain,variant),retriever=retriever,domain=domain,variant=variant,split='test',n_questions=n,
                    n_users=USERS[domain],native=str(directory),labels=str(labels),label_schema=label_schema,joint=str(joint),
                    native_manifest_sha256=sha(directory/'manifest.json'),native_complete_sha256=sha(directory/'COMPLETE'),evidence_sha256=evidence))
    require(len(result)==30 and sum(c['n_questions'] for c in result)==155410,'Wrong complete supplement coverage')
    return result


def metadata_model_proof():
    """Fast preregistration proof; formal inference verifies actual weights."""
    for name,h in SFT_FILES.items():
        if name!='adapter_model.safetensors':require(sha(ADAPTER/name)==h,'Fixed SFT metadata changed')
    seal=read(ADAPTER/'COMPLETE');progress=read(ADAPTER/'progress.json');cfg=read(ADAPTER/'run_config.json')
    require(seal['adapter_sha256']==SFT_SHA and progress['update']==4375 and progress['epoch']==1 and progress['epoch_endpoint'] is True and
        cfg['stage']=='joint_sft_stage1_stage2_native210k','Wrong frozen SFT endpoint')
    return dict(model=str(MODEL),adapter=str(ADAPTER),model_lock=str(MODEL_LOCK),base_sha256=BASE_SHA,adapter_sha256=SFT_SHA,
        metadata_sha256={str(ADAPTER/n):h for n,h in SFT_FILES.items() if n!='adapter_model.safetensors'},
        formal_inference_must_verify_weights=True,weights_read_for_prepare=False)


def verify_recipe(plan_path=PLAN):
    plan_path=Path(plan_path).resolve();plan=read(plan_path);out=Path(plan['supplement_root']);recipe=read(out/'recipe.json');prepared=read(out/'PREPARED.json')
    require(plan['schema']=='usersim_baseline_campaign_plan_v1' and recipe['schema']==SCHEMA+'_recipe' and prepared['status']=='PASS' and
        prepared['recipe_sha256']==sha(out/'recipe.json') and prepared['plan_sha256']==sha(plan_path) and recipe['source_sha256']==source_identity()==plan['source_sha256'],
        'Supplement source/plan/recipe is not sealed')
    require(recipe['cohorts']==metadata_cohorts() and recipe['model']==metadata_model_proof() and recipe['resamples']==2000 and recipe['seed']==42 and
        recipe['n_cohort_questions']==155410 and recipe['n_author_queries']==15541 and recipe['policy']=='sft4375' and
        recipe['single_physical_gpu_per_worker'] is True and plan['gpu_ids']==[0,3,6,7],'Changed fixed model/data/bootstrap/scheduling protocol')
    from prepare_cross_retriever_sft_campaign import make_plan
    require(plan==make_plan(recipe,plan_path),'Campaign stages differ from the fixed complete priority-gated DAG')
    return recipe,plan


def get_cohort(recipe,key):
    matches=[c for c in recipe['cohorts'] if c['key']==key];require(len(matches)==1,'Unknown or duplicate cohort');return matches[0]


def strict_dataset(spec):
    sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(ROOT/'vendor/decider')]
    if spec['retriever']=='sasrec':from decider_usersim.sidreasoner_sasrec_transfer_rerank import TransferDataset
    else:from decider_usersim.sidreasoner_multi_retriever_rerank import TransferDataset
    data=TransferDataset(spec['native'],verify_hashes=True)
    require(len(data)==spec['n_questions'] and sha(data.directory/'manifest.json')==spec['native_manifest_sha256'] and
        sha(data.directory/'COMPLETE')==spec['native_complete_sha256'] and data.manifest['full_official_split'] is True and
        data.manifest['domain']==spec['domain'] and data.manifest['rank_hint_variant']==spec['variant'] and
        data.manifest['retrieval_model']==('SASRec' if spec['retriever']=='sasrec' else spec['retriever']),'Wrong or partial fixed native cohort')
    return data


def gt_guard(allowed_label=None):
    """Scorer opens exactly its selected GT file only after prediction proofs."""
    state={'allowed_label':None,'blocked':[]}
    def guard(event,args):
        if event=='open' and args and isinstance(args[0],(str,bytes,os.PathLike)):
            p=Path(os.fsdecode(args[0])).resolve();name=p.name
            if name=='labels.jsonl' or name=='golds.bin' or ('gold' in name and p.suffix=='.npy'):
                if state['allowed_label'] is not None and p==state['allowed_label']:return
                state['blocked'].append(str(p));raise PermissionError('Supplement denies GT before complete prediction audit: '+str(p))
    state['candidate_label']=Path(allowed_label).resolve() if allowed_label is not None else None
    return state,guard
