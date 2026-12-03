#!/usr/bin/env python3
"""Independently preregister and finalize the UserMirrorer parent-weight contrast.

The frozen original baseline finalizer is not changed. The parent runs both
matched direct and greedy512 reasoning variants, retaining every original UID.
No variant is selected using test scores. Preparation never reads label files;
final scoring is a separate CPU stage after sealed inference completion.
"""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
import fcntl
import json
from pathlib import Path
import sys

import compare_baselines as comparison
import finalize_campaign as original_finalizer
from append_external_report import append_report
from metrics import atomic_json,digest,require
from prepare_parent_qwen25 import (BASE,ROOT,REPO,REVISION,DIRECTORY,ADAPTER_SHA,TOKENIZER_NAMES,verify_model,jhash)

SCHEMA='usermirrorer_parent_weight_supplement_v1'
MODES=('direct','reasoning')
EXCLUDED_UID='mind_large_dev_298825_N21018'
SOURCES=('scripts/baselines/prepare_parent_supplement.py','scripts/baselines/prepare_parent_qwen25.py',
 'scripts/baselines/usermirrorer_adapter.py','scripts/baselines/prepare_usermirrorer.py',
 'scripts/baselines/run_campaign_v2.py','scripts/baselines/run_campaign.py',
 'scripts/baselines/metrics.py','scripts/baselines/compare_baselines.py','scripts/baselines/finalize_campaign.py',
 'scripts/baselines/append_external_report.py','scripts/baselines/prepare_benchmark.py',
 'scripts/append_mixed_experiment_report.py')


def read(path):return json.loads(Path(path).read_text())
def now():return datetime.now(timezone.utc).isoformat()
def source_identity():return {str(ROOT/p):digest(ROOT/p) for p in SOURCES}
def strict_json(path,obj):
    path=Path(path)
    if path.exists():require(read(path)==obj,'Existing supplement artifact differs: '+str(path))
    else:atomic_json(path,obj)


def option(argv,name):
    require(argv.count(name)==1,'Need one explicit '+name)
    return argv[argv.index(name)+1]


def matched_argv(argv,parent_model,output):
    require(option(argv,'--prompt-style')=='usermirrorer','Parent contrast must preserve official UserMirrorer prompt')
    required={'--backend':'vllm','--max-input-tokens':'16384','--analysis-max-tokens':'512',
              '--batch-size':'8','--gpu-memory-utilization':'0.90','--history-policy':'frozen_keep_all',
              '--num-shards':'4','--seed':'20261022'}
    for name,value in required.items():require(option(argv,name)==value,'Unmatched fixed recipe: '+name)
    require('--enforce-eager' in argv and '--no-enforce-eager' not in argv,'Both arms must use eager')
    require('--model-manifest' not in argv and '--tokenizer-path' not in argv and '--model-label' not in argv,
            'Unexpected original UserMirrorer model identity overrides')
    result=list(argv)
    result[result.index('--model-path')+1]=str(parent_model)
    result[result.index('--output')+1]=str(output)
    result+=['--tokenizer-path',str(parent_model/'tokenizer'),'--model-manifest',str(parent_model/'baseline_model_manifest.json'),
             '--model-label',REPO]
    return result


def scope_statement():
    return {'schema':'usersim_scientific_score_scope_v1','primary_task':'single-step conditional discrete user response distribution',
      'scales':{
       'rating':'Explicit rating values: Amazon/Google1..5; MovieLens0.5..5 in0.5steps. E[rating]=sum(p*rating_value).',
       'watch_ratio':'Expected ordinal bin index, options0..5, not an estimate in actual playback/duration ratio units.',
       'watch_time':'Expected ordinal interval index from declared option_values, not seconds. Open-ended final interval prevents interpreting it as physical time.',
       'binary':'Probability of option1=Yes under the supplied balanced or natural cohort sampling distribution.'},
      'correlation':'Within one task and its explicit scale; never pool unrelated action/rating tasks.',
      'calibration':'ECE/NLL/Brier on supplied artificial balanced cohorts do not certify natural-population probability calibration.',
      'reranking':'SID-group relevance/rank metrics are distinct from actual-item exact recommendation metrics; cross-encoder slate-softmax is not a calibrated response probability.',
      'generalization':'Historical project test inspection and incompletely auditable public pretraining prevent claims of untouched benchmark or fully proven unseen pretraining.',
      'parent_contrast':'Qwen2.5-3B-Instruct vs UserMirrorer changes weights only, with identical prompt/tokenizer/recipe within each direct or reasoning arm; does not capacity/data-match Decider.',
      'usermirrorer_exposure':'Known MIND/KuaiRec training and1 confirmed MIND event overlap; MIND3999 diagnostic removes only that known event, not all possible exposure.',
      'not_measured':['closed-loop simulator realism','causal policy value','joint multi-action consistency','long-term user preference drift']}


def entries(base):
    base=Path(base);data=base/'runs/data/test';result=[]
    for mode in MODES:
        for parent in (False,True):
            key=('qwen25_parent_' if parent else 'usermirrorer_')+mode
            folder=base/'runs/llm'/key;preds=[folder/f'shard{i}/predictions.jsonl' for i in range(4)]
            result.append({'key':key,'label':('Qwen2.5-3B parent ' if parent else 'UserMirrorer ')+mode,'scope':'ood7',
                'input_path':str(data/'inputs.jsonl'),'label_path':str(data/'labels.jsonl'),
                'metrics_path':str(folder/'metrics.json'),'prediction_paths':list(map(str,preds)),
                'seal_paths':[str(p.with_name(p.name+'.COMPLETE.json')) for p in preds],
                'reference_key':None if parent else 'qwen25_parent_'+mode,
                'exposure':('General official parent pretraining overlap unknown; not proven fully unseen.' if parent else
                 'UserMirrorer target-domain-exposed: MIND/KuaiRec and1 confirmed public MIND event overlap; retains same primary queries.')})
    return result


def prepare(base=BASE,out=None):
    base=Path(base).resolve();out=Path(out or base/'runs/parent_supplement').resolve()
    require(out.is_relative_to(base),'Supplement must reside on data3')
    model=base/'models'/DIRECTORY;manifest=verify_model(model)
    proof=out/'prompt_equivalence.json';pp=read(proof)
    require(pp['status']=='PASS' and pp['history_dropped']==0 and pp['frozen_adapter_sha256']==ADAPTER_SHA,
            'Missing honest CPU prompt equivalence proof')
    require(pp['parent_model_manifest_sha256']==digest(model/'baseline_model_manifest.json'),'CPU proof binds another parent model')
    umtok=base/'models/UserMirrorer-Qwen-DPO/tokenizer'
    require(all(digest(umtok/n)==digest(model/'tokenizer'/n)==pp['tokenizer_files_sha256'][n] for n in TOKENIZER_NAMES),
            'Parent/UserMirrorer tokenizer bytes differ')
    original_plan=base/'runs/campaign/usermirrorer_plan.json';original=read(original_plan)
    expected_sources=original['source_sha256']
    for path,want in expected_sources.items():
        p=Path(path) if Path(path).is_absolute() else ROOT/path
        require(digest(p)==want,'Original UM recipe source changed')
    input_ready=base/'runs/data/test/READY.json';ready=read(input_ready)
    require(ready['rows']==31695 and ready['inputs']['sha256']==pp['input_sha256'],'Parent fixed cohort differs')
    require(digest(ready['inputs']['path'])==ready['inputs']['sha256'],'Frozen input changed')
    um_prepared=base/'models/UserMirrorer-Qwen-DPO/PREPARED.json'
    um_model=read(um_prepared)
    require(um_model['status']=='PASS','Original UM model not sealed')
    pins={str(p):digest(p) for p in [proof,input_ready,original_plan,model/'baseline_model_manifest.json',um_prepared,
                                   base/'runs/campaign/usermirrorer_exposure_audit/audit.json']}
    source=source_identity();stages=[]
    for mode in MODES:
        parents=[]
        for shard in range(4):
            key=f'qwen25_parent_{mode}_{shard}';parents.append(key)
            orig=[s for s in original['stages'] if s['key']==f'usermirrorer_{mode}_{shard}']
            require(len(orig)==1,'Missing exact original UM shard recipe')
            argv=orig[0]['argv'];require(option(argv,'--inference-mode')==mode and option(argv,'--shard-index')==str(shard),
                                      'UM arm/shard recipe mismatch')
            require(Path(option(argv,'--input')).resolve()==Path(ready['inputs']['path']).resolve(),'UM comparison input differs')
            output=base/f'runs/llm/qwen25_parent_{mode}/shard{shard}/predictions.jsonl'
            cmd=matched_argv(argv,model,output)
            stages.append({'key':key,'argv':cmd,'dependencies':[],'resource':'gpu','workdir':str(ROOT),
                'ready_files':[{'path':p,'sha256':h} for p,h in pins.items()],
                'complete_files':[str(output),str(output.with_name(output.name+'.COMPLETE.json'))],
                'resume_flag':'--resume','resume_files':[str(output.with_name(output.name+'.run_config.json'))],
                'max_retries':0,'retry_exit_codes':[],'env':{'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2'}})
        folder=base/f'runs/llm/qwen25_parent_{mode}'
        stages.append({'key':'score_qwen25_parent_'+mode,'resource':'cpu','dependencies':parents,'workdir':str(ROOT),
            'argv':[str(base/'envs/response/bin/python'),str(ROOT/'scripts/baselines/metrics.py'),
                    '--inputs',ready['inputs']['path'],'--labels',str(base/'runs/data/test/labels.jsonl'),
                    '--predictions',*[str(folder/f'shard{i}/predictions.jsonl') for i in range(4)],'--out',str(folder/'metrics.json')],
            'ready_files':[],'complete_files':[str(folder/'metrics.json')],'max_retries':0})
    prereg={'schema':SCHEMA+'_plan','base':str(base),'out':str(out),'entries':entries(base),
        'source_sha256':source,'evidence_sha256':pins,'parent_repo':REPO,'parent_revision':REVISION,
        'test_input_sha256':ready['inputs']['sha256'],
        'expected_tokenizer_files_sha256':pp['tokenizer_files_sha256'],
        'model_identity_sha256':{'parent':jhash(manifest),'usermirrorer':jhash(um_model)},
        'hypothesis':'Within identical prompt/tokenizer/recipe, quantify effect of UserMirrorer weight training versus released parent weights.',
        'arms':'Both direct andgreedy512reasoning reported; no winner selection fromtest metrics.',
        'diagnostic':{'name':'exclude_known_event_overlap','domain':'mind','excluded_uids':[EXCLUDED_UID],
            'keys':[e['key'] for e in entries(base)],'expected_rows':3999,'primary_test_unchanged':True,
            'claim':'One known event excluded equally fromall4arms; not proof offullpretrainingcleanliness.'},
        'resamples':1000,'seed':20261022,'anchor':'usermirrorer-parent-contrast-20261022',
        'eligibility':'all4shards each arm PASS + full31695UID coverage + unchanged config/model/input chain; failures are unavailable, never imputed'}
    out.mkdir(parents=True,exist_ok=True)
    strict_json(out/'science_scope.json',scope_statement());strict_json(out/'preregistration.json',prereg)
    reference_ready=[]
    for mode in MODES:
        folder=base/f'runs/llm/usermirrorer_{mode}'
        reference_ready += [str(folder/'metrics.json')]
        for i in range(4):
            p=folder/f'shard{i}/predictions.jsonl';reference_ready += [str(p),str(p.with_name(p.name+'.COMPLETE.json'))]
    stages.append({'key':'finalize_parent_contrast','resource':'cpu','workdir':str(ROOT),
        'dependencies':['score_qwen25_parent_'+m for m in MODES],
        'ready_files':reference_ready+[str(out/'preregistration.json'),str(out/'science_scope.json')],
        'argv':[str(base/'envs/response/bin/python'),str(Path(__file__).resolve()),'finalize','--base',str(base),'--out',str(out),'--append'],
        'complete_files':[str(out/'COMPLETE.json')],'max_retries':0})
    plan={'schema':'usersim_baseline_campaign_plan_v1','gpu_ids':[0,3,6,7],'source_root':str(ROOT),
          'source_sha256':source,'stages':stages,'scientific_registration':str(out/'preregistration.json'),
          'comparison':'Only released checkpoint weights differ within each prompt/inference-mode pair.'}
    strict_json(out/'campaign_plan.json',plan)
    strict_json(out/'PREPARED.json',{'schema':SCHEMA+'_prepared','status':'PASS',
       'preregistration_sha256':digest(out/'preregistration.json'),'campaign_plan_sha256':digest(out/'campaign_plan.json'),
       'science_scope_sha256':digest(out/'science_scope.json'),'source_sha256':source})
    return plan


def verify_preregistration(out):
    out=Path(out);proof=read(out/'PREPARED.json');p=read(out/'preregistration.json')
    require(proof['status']=='PASS' and proof['preregistration_sha256']==digest(out/'preregistration.json') and
            proof['campaign_plan_sha256']==digest(out/'campaign_plan.json') and
            proof['science_scope_sha256']==digest(out/'science_scope.json'),'Supplement registration changed')
    require(p['source_sha256']==source_identity()==proof['source_sha256'],'Supplement runtime source changed')
    for path,want in p['evidence_sha256'].items():require(digest(path)==want,'Changed matched contrast prerequisite: '+path)
    return p


def validate_arm(entry,plan):
    evidence={};comparison.verify_seals(entry['seal_paths'],evidence)
    is_parent=entry['key'].startswith('qwen25_parent_')
    model_dir=Path(plan['base'])/'models'/(DIRECTORY if is_parent else 'UserMirrorer-Qwen-DPO')
    for index,path in enumerate(entry['prediction_paths']):
        path=Path(path);require(str(path.resolve()) in evidence,'Unsealed predictions')
        cfg=read(path.with_name(path.name+'.run_config.json'));seal=read(path.with_name(path.name+'.COMPLETE.json'))
        require(seal['status']=='PASS' and seal['n_failures']==0 and cfg['prompt_style']=='usermirrorer' and
                cfg['input_identity']['total_rows']==31695 and cfg['input_identity']['shard_index']==index and
                cfg['input_identity']['num_shards']==4 and cfg['history_policy']=='frozen_keep_all' and
                cfg['temperature']==1.0 and cfg['backend']=='vllm' and cfg['dtype']=='bfloat16' and
                cfg['batch_size']==8 and cfg['enforce_eager'] is True and cfg['seed']==20261022,
                'Arm changed matched inference recipe')
        require(cfg['input_identity']['input_sha256']==plan['test_input_sha256'] and
                cfg['tokenizer_files_sha256']==plan['expected_tokenizer_files_sha256'] and
                cfg['model_identity_sha256']==plan['model_identity_sha256']['parent' if is_parent else 'usermirrorer'] and
                Path(cfg['model_path']).resolve()==model_dir.resolve() and
                Path(cfg['tokenizer_path']).resolve()==(model_dir/'tokenizer').resolve(),
                'Arm model/tokenizer/input identity differs from preregistration')
        require(cfg['max_input_tokens']==16384 and cfg['analysis_max_tokens']==512 and cfg['tensor_parallel_size']==1,
                'Arm context/reasoning/parallel budget differs')
        require(cfg['source_sha256']['scripts/baselines/usermirrorer_adapter.py']==ADAPTER_SHA,
                'Different frozen prompt/scoring implementation')
        require(cfg['inference_mode']==entry['key'].rsplit('_',1)[1],'Arm inference mode differs')
    return evidence


def finalize(base=BASE,out=None,append=False):
    base=Path(base).resolve();out=Path(out or base/'runs/parent_supplement').resolve();plan=verify_preregistration(out)
    if (out/'COMPLETE.json').exists():
        complete=read(out/'COMPLETE.json')
        for path,want in complete['files_sha256'].items():require(digest(out/path)==want,'Completed parent report changed')
        for path,want in complete['evidence_sha256'].items():require(digest(path)==want,'Completed parent evidence changed')
        return complete
    evidence=dict(plan['evidence_sha256']);available=[];unavailable={};compact_cache={}
    for e in plan['entries']:
        try:
            evidence.update(validate_arm(e,plan));evidence.update(original_finalizer.validate_entry({**e,'controller':'parent_supplement'},compact_cache,out))
        except Exception as exc:unavailable[e['key']]={'type':type(exc).__name__,'error':str(exc)}
        else:available.append(e)
    require(not unavailable,'Matched contrast requires every preregistered arm; unavailable='+json.dumps(unavailable))
    registry={'schema':comparison.SCHEMA,'predeclared_plan_sha256':digest(out/'preregistration.json'),'entries':available}
    strict_json(out/'registry.json',registry)
    result=comparison.run(out/'registry.json',out/'comparison',resamples=1000,seed=20261022)
    diagnostic=original_finalizer.fixed_exclusion_diagnostic(available,plan,out)
    report='\n'.join(['# UserMirrorer parent-weight contrast','',
        'The released Qwen2.5-3B-Instruct parent and UserMirrorer use identical official tokenizer bytes, official UserMirrorer prompts, supplied histories, option scoring, precision and inference budgets within each arm. Only checkpoint weights differ. This does not control training data or model capacity against Decider.',
        '', 'Both direct and greedy512 reasoning arms were fixed before their test results; both are reported, without selecting a winning variant.',
        '', 'Known UserMirrorer training-domain exposure and the confirmed MIND event overlap remain visible. The full31695 primary cohort is preserved. The MIND3999 diagnostic only removes one known event and cannot establish complete absence of contamination.',
        '', 'Numeric-scale correction: rating expectations use actual declared ratings. Watch-ratio and watch-time expectations use ordinal bin indices, not playback ratios or seconds. Calibration reflects the supplied sampling distribution.',
        '',(out/'comparison/report.md').read_text(),'','## Fixed known-event diagnostic','',
        (out/'exclude_known_event_overlap/comparison/report.md').read_text(),'','[Scientific scope](science_scope.json)',''])
    reportpath=out/'report.md'
    if reportpath.exists():require(reportpath.read_text()==report,'Changed completed supplement report')
    else:reportpath.write_text(report)
    reportpins={str(out/p):digest(out/p) for p in ['preregistration.json','PREPARED.json','science_scope.json','registry.json',
        'report.md','comparison/COMPLETE','exclude_known_event_overlap/comparison/COMPLETE']}
    if append:append_report(reportpath,plan['anchor'],'UserMirrorer versus its released parent: matched weight contrast',
                            reportpins,out/'append_transaction',root=ROOT,allowed_base=base)
    files=['preregistration.json','PREPARED.json','science_scope.json','registry.json','report.md',
           'comparison/COMPLETE','exclude_known_event_overlap/comparison/COMPLETE']
    if append:files.append('append_transaction/audit.json')
    complete={'schema':SCHEMA,'status':'PASS','rows_per_arm':31695,'arms':4,'appended_to_exp_res':append,
        'files_sha256':{p:digest(out/p) for p in files},'evidence_sha256':{**evidence,**reportpins},'completed_at':now()}
    strict_json(out/'COMPLETE.json',complete);return complete


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=('prepare','finalize'))
    p.add_argument('--base',type=Path,default=BASE);p.add_argument('--out',type=Path);p.add_argument('--append',action='store_true')
    args=p.parse_args(argv);out=Path(args.out or args.base/'runs/parent_supplement');out.mkdir(parents=True,exist_ok=True)
    with (out/'supplement.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        result=prepare(args.base,out) if args.mode=='prepare' else finalize(args.base,out,args.append)
    print(json.dumps({'status':'PREPARED' if args.mode=='prepare' else result['status'],'out':str(out)}),flush=True)
    return 0

if __name__=='__main__':raise SystemExit(main())
