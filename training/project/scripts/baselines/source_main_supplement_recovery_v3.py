#!/usr/bin/env python3
"""Post-GPU-attempt config-alias recovery of the fixed matched30k benchmark.

This is not the old CPU-only recovery. Eight failed GPU attempts are retained;
four complete old v8 shards may be reused, while SFT/RL require fresh V3 outputs.
The frozen derivative/scoring/CI engine is reused in an isolated namespace.
"""
from __future__ import annotations
import argparse
import copy
import fcntl
from pathlib import Path
import time

import source_main_supplement as engine
import finalize_baseline_stories as sealed
import prepare_source_native_campaign_v3 as producer
from recovery_consumer_runtime import isolated,presentation_literal

ROOT=sealed.ROOT;BASE=sealed.BASE
SCHEMA=engine.SCHEMA
REVISION='post_gpu_native_config_alias_recovery_v3'
REG_SCHEMA='usersim_source_post_gpu_config_alias_recovery_v3'
ANCHOR='usersim-source-matched30000-20261022-native-config-alias-recovery-v3'
CONFIG_SHA='6cb8daca9fb653c61485ff7452fc068bacd5c27cbee659ecd24b47186b0d1b52'
NATIVE_SCHEMAS={'decider_v8_zero':'native_decider_input_only_usersim_v2_exact_model_allowlist',
 'sft4375':'native_decider_input_only_usersim_v3_exact_model_and_legacy_config_allowlist',
 'joint_rl4':'native_decider_input_only_usersim_v3_exact_model_and_legacy_config_allowlist'}
read=sealed.read;sha=sealed.digest;require=sealed.require;atomic=sealed.atomic;stable=sealed.stable
OLD_SAMPLING_LITERAL='This is a fixed compute-budget matched test, not full source-test evaluation. Within each action its original natural class distribution is retained. The three native policies and four response controls were predeclared; no test score selects a checkpoint, threshold or included model.'
NEW_SAMPLING_LITERAL='This is the unchanged fixed matched30000 test, not a population-natural sample: KuaiSAR uses label-blind UID-hash2000 per task; MovieLens was originally GT-balanced at1000 per each of10 ratings. Its earlier cutoffs and upstream visible-history truncation are retained; frozen visible histories are unchanged. See the sealed source_sampling_semantics audit for the exact sampling and history limits. The three native policies and four controls were predeclared; no test score selects a checkpoint, threshold or included model.'


def presentation_run():return presentation_literal(engine.run,OLD_SAMPLING_LITERAL,NEW_SAMPLING_LITERAL)


def source_identity():
    names=('source_main_supplement_recovery_v3.py','recovery_consumer_runtime.py','native_decider_adapter_v3.py','prepare_source_native_campaign_v3.py')
    return {**sealed.source_identity(),**engine.source_identity(),str(ROOT/'scripts/append_mixed_experiment_report.py'):sha(ROOT/'scripts/append_mixed_experiment_report.py'),
            **{str(Path(__file__).with_name(n)):sha(Path(__file__).with_name(n)) for n in names}}


def native_directory(base,key,index):
    folder='source_native' if key=='decider_v8_zero' else 'source_native_v3'
    return Path(base)/'runs'/folder/key/f'shard{index}'


def validate_stop(base,evidence):
    path=Path(base)/'runs/native_config_alias_recovery/STOPPED_CPU_CONSUMERS.json';obj=read(path)
    require(obj.get('schema')=='native_config_alias_recovery_stopped_cpu_consumers_v1' and obj.get('status')=='PASS' and
            obj['all_original_gpu_workers_left_running'] is True and obj['no_frozen_files_modified'] is True,'Missing explicit owned-CPU-consumer stop registration')
    required={'source_main_supplement_recovery_v2','final_stories','scientific_results','joint_ce_control_execution_v2'}
    records=obj['records'];require(len(records)==4 and {Path(x['directory']).name for x in records}==required,'Recovery stop scope differs')
    for record in records:
        require(record['status']=='STOPPED_FOR_EXPLICIT_RECOVERY' and record['terminal_observed'] is True and record['gpu_workers_signalled'] is False and
                record['complete_existed_before_stop'] is False,'Recovery overwrote completed work or touched GPU workers')
        p=Path(record['stop_proof_path']);require(sha(p)==record['stop_proof_sha256'] and read(p)=={k:v for k,v in record.items() if k not in ('stop_proof_path','stop_proof_sha256')},'Stop proof differs')
        evidence[str(p)]=sha(p)
        if Path(record['directory']).name=='joint_ce_control_execution_v2':require(record['all_ce_stages_pending_without_attempts'] is True,'CE had begun under the old priority gate')
    evidence[str(path)]=sha(path)


def failed_attempts(base,old_plan,evidence):
    result=[];directory=Path(base)/'runs/campaign/source_native_execution_v2'
    for key in ('sft4375','joint_rl4'):
        for index in range(4):
            name=f'infer_{key}_{index}';path=directory/'stages'/name/'state.json';state=read(path)
            require(state['key']==name and state['status']=='FAIL' and state['plan_sha256']==old_plan and len(state['attempts'])==1,'Old failed stage identity differs')
            attempt=state['attempts'][0]
            require(attempt['exit_code']==1 and attempt['exit_code_observed'] is True and attempt.get('process_identity') and
                    attempt['plan_sha256']==old_plan,'Failure was not an observed GPU attempt')
            argv=attempt['argv'];oldout=Path(base)/'runs/source_native'/key/f'shard{index}'
            require(argv[argv.index('--policy')+1]==key and int(argv[argv.index('--shard-index')+1])==index and
                    Path(argv[argv.index('--out')+1])==oldout,'Old failure model/shard/output differs')
            outputs={}
            for p in oldout.glob('*'):
                if p.suffix=='.jsonl':
                    require(p.stat().st_size==0,'Failed shard contains nonempty predictions; cannot claim zero-output recovery');outputs[p.name]=p.stat().st_size
            require(not (oldout/'COMPLETE').exists(),'Failed shard unexpectedly has a producer completion seal')
            log=path.with_name('run.log');require(log.is_file(),'Missing retained failed log')
            evidence[str(path)]=sha(path);evidence[str(log)]=sha(log)
            result.append(dict(key=name,state_path=str(path),state_sha256=sha(path),observed_exit_code=1,prediction_bytes=outputs,
                               no_producer_complete=True,output_directory=str(oldout)))
    return result


def validate_alias_cpu(path,evidence):
    path=Path(path);proof=read(path)
    require(proof['schema']=='native_decider_v3_legacy_config_alias_cpu_ready_v1' and proof['status']=='PASS' and proof['same_weights_tokenizer_scoring'] is True and proof['old_root_data_still_denied'] is True and proof['no_gpu'] is True,'V3 CPU alias audit failed')
    aliases=proof['exact_aliases'];require(set(aliases)=={'sft4375','joint_rl4'},'Both predeclared LoRA policies need CPU alias evidence')
    expected_config={'sft4375':'fa4ef396ebdc03806418d12b43237170db62de96cc0132ae7203a3d155fcf5ae',
                     'joint_rl4':'68d8f5dcf24973b6c9e792ca3397968728a4182768a2a1ef8e924f0c2a5c365f'}
    for policy,alias in aliases.items():
        require(alias['legacy_sha256']==alias['resolved_sha256']==CONFIG_SHA and
                Path(alias['legacy_config_path']).resolve()==(ROOT/'data/models/decider_2b_v8/config.json').resolve(), 'Alias is not exactly the hash-pinned legacy base config')
        for name,h in [(alias['legacy_config_path'],alias['legacy_sha256']),(alias['resolved_config_path'],alias['resolved_sha256']),
                       (alias['adapter_config'],alias['adapter_config_sha256'])]:
            require(sha(name)==h,'Alias config bytes changed');evidence[str(Path(name).resolve())]=h
        require(alias['adapter_config_sha256']==expected_config[policy],'Unexpected adapter config identity')
    for name,h in proof['source_sha256'].items():
        p=Path(name) if Path(name).is_absolute() else ROOT/name;require(sha(p)==h,'CPU alias source changed');evidence[str(p)]=h
    evidence[str(path)]=sha(path)
    return proof


def validate_native_plan(plan,base):
    expected={str(native_directory(base,k,i)):(k,i) for k in ('sft4375','joint_rl4') for i in range(4)};seen=set();smokes=set()
    gpu=[s for s in plan['stages'] if s['resource']=='gpu'];require(len(gpu)==11,'V3 must run three real smokes plus eight fresh production shards')
    for stage in gpu:
        argv=stage['argv'];require(any(Path(x).name=='native_decider_adapter_v3.py' for x in argv),'V3 GPU stage uses another adapter')
        require('--forbidden-path' in argv and str(ROOT/'data') in argv,'Real V3 probes must exercise original ROOT/data guard')
        destination=str(Path(argv[argv.index('--out')+1]).resolve())
        if destination in expected:
            key,index=expected[destination];require(destination not in seen,'Duplicate V3 output');seen.add(destination)
            require(argv[argv.index('--policy')+1]==key and int(argv[argv.index('--shard-index')+1])==index and
                    Path(argv[argv.index('--compiled')+1])==Path(base)/'runs/native_source_test_main30000' and '--allow-smoke' not in argv,
                    'V3 production model/shard/UID cache differs')
            require(argv[argv.index('--batch-rows')+1]=='2' and argv[argv.index('--batch-tokens')+1]=='16384','Inference batching changed during technical recovery')
        else:
            require('--allow-smoke' in argv and Path(destination).is_relative_to(Path(base)/'runs/source_native_v3/smoke'),'Unregistered V3 GPU stage')
            smokes.add(argv[argv.index('--policy')+1])
    require(seen==set(expected) and smokes=={'base','sft4375','joint_rl4'},'V3 GPU coverage incomplete')


def prepare(base=BASE,out=None):
    base=Path(base).resolve();out=Path(out or base/'runs/source_main_supplement_recovery_v3').resolve()
    require(out==base/'runs/source_main_supplement_recovery_v3','Fixed separate V3 aggregate directory required')
    previous=base/'runs/source_main_supplement_recovery_v2';old=engine.verify_plan(previous);evidence={}
    validate_stop(base,evidence);failures=failed_attempts(base,old['controllers']['native']['plan_sha256'],evidence)
    native_plan=base/'runs/campaign/source_native_plan_v3.json';producer=read(native_plan);validate_native_plan(producer,base)
    cpu=base/'runs/source_native_v3/ADAPTER_CPU_READY.json';validate_alias_cpu(cpu,evidence)
    for p in [previous/'plan.json',previous/'PREPARED.json',previous/'recovery_registration.json',native_plan,native_plan.with_suffix('.COMPLETE.json'),
              base/'runs/native_source_test_main30000/READY.json',base/'runs/native_source_test_main30000/COMPLETE.json']:
        evidence[str(p)]=sha(p)
    models=copy.deepcopy(old['models'])
    for model in models:
        if model['kind']=='native':
            model['prediction_paths']=[str(native_directory(base,model['key'],i)/'predictions.jsonl') for i in range(4)]
            model['seal_paths']=[str(native_directory(base,model['key'],i)/'COMPLETE') for i in range(4)]
    registration=dict(schema=REG_SCHEMA,status='PASS',implementation_revision=REVISION,previous_supplement=str(previous),
        previous_plan_sha256=sha(previous/'plan.json'),old_failed_gpu_attempts=failures,old_gpu_attempts_existed=True,
        recovery_kind='Post-GPU technical read-guard repair; not CPU-only or test-performance-based',
        native_plan=str(native_plan),native_plan_sha256=sha(native_plan),native_controller=str(base/'runs/campaign/source_native_execution_v3'),
        producer_mapping=str(base/'runs/source_native_v3/producer_mapping.json'),producer_mapping_complete=str(base/'runs/source_native_v3/COMPLETE.json'),
        required_native_models=list(engine.NATIVE_KEYS),required_native_rows_per_model=30000,required_aggregate_registry_entries=10,
        full_original_scientific_scope_required=True,failed_models_may_not_be_silently_na=True,
        alias_cpu_proof=str(cpu),alias_cpu_sha256=sha(cpu),scientific_protocol_unchanged=True,
        presentation_only_literal_replacement=presentation_run()[1],
        reuse='Only four complete v8 V2 shards; three original validation smokes retained as historical evidence, three new V3 real smokes required',
        source_sha256=source_identity(),evidence_sha256=evidence)
    out.mkdir(parents=True,exist_ok=True);stable(out/'recovery_registration.json',registration)
    plan=copy.deepcopy(old);plan.update(models=models,anchor=ANCHOR,implementation_revision=REVISION,source_sha256=source_identity(),
        recovery_registration={'path':str(out/'recovery_registration.json'),'sha256':sha(out/'recovery_registration.json')})
    plan['controllers']['native']=dict(directory=registration['native_controller'],plan_path=str(native_plan),plan_sha256=sha(native_plan))
    plan['evidence_sha256'].update(evidence);plan['evidence_sha256'][str(out/'recovery_registration.json')]=sha(out/'recovery_registration.json')
    plan['source_test_scope']='Matched30000 unchanged: KuaiSAR UID-hash2000/task; MovieLens original10rating-balanced10000. Post-GPU config-alias technical recovery, no new model/data/probability selection.'
    stable(out/'plan.json',plan);stable(out/'PREPARED.json',dict(status='PASS',plan_sha256=sha(out/'plan.json'),predeclared_models=7,
        implementation_revision=REVISION,recovery_registration_sha256=sha(out/'recovery_registration.json')))
    verify_plan(out);return registration


def verify_plan(out):
    out=Path(out).resolve();p=read(out/'plan.json');s=read(out/'PREPARED.json');r=read(out/'recovery_registration.json')
    require(p['schema']==SCHEMA+'_plan' and p['source_sha256']==source_identity() and s['plan_sha256']==sha(out/'plan.json') and
            p['implementation_revision']==s['implementation_revision']==r['implementation_revision']==REVISION and r['schema']==REG_SCHEMA and r['status']=='PASS','Changed V3 registration/runtime')
    require(r['source_sha256']==source_identity() and s['recovery_registration_sha256']==p['recovery_registration']['sha256']==sha(out/'recovery_registration.json'), 'V3 registration is not sealed')
    require(r['presentation_only_literal_replacement']==presentation_run()[1],'Changed registered presentation-only correction')
    for name,h in p['evidence_sha256'].items():require(sha(name)==h,'Changed V3 registration prerequisite: '+name)
    require(len(p['models'])==7 and {m['key'] for m in p['models']}==set(engine.NATIVE_KEYS)|set(engine.CONTROL_KEYS),'V3 scientific model scope changed')
    require(Path(p['base'])/'runs/source_main_supplement_recovery_v3'==out and p['anchor']==ANCHOR and
            r['full_original_scientific_scope_required'] is True and r['failed_models_may_not_be_silently_na'] is True and
            r['old_gpu_attempts_existed'] is True and r['scientific_protocol_unchanged'] is True,'Invalid post-GPU recovery scope')
    old=engine.verify_plan(Path(p['base'])/'runs/source_main_supplement_recovery_v2')
    validate_protocol(p,old)
    require(r['previous_plan_sha256']==sha(Path(r['previous_supplement'])/'plan.json') and
            r['previous_supplement']==str(Path(p['base'])/'runs/source_main_supplement_recovery_v2'),'Old source protocol differs')
    return p


def validate_protocol(plan,old):
    """The repair may change provenance/output routing, never the benchmark."""
    allowed={'models','anchor','implementation_revision','source_sha256','recovery_registration','controllers','evidence_sha256','source_test_scope'}
    require({k:v for k,v in plan.items() if k not in allowed}=={k:v for k,v in old.items() if k not in allowed},'Recovery changes the fixed scientific protocol')
    expected=copy.deepcopy(old['models'])
    for model in expected:
        if model['kind']=='native':
            model['prediction_paths']=[str(native_directory(plan['base'],model['key'],i)/'predictions.jsonl') for i in range(4)]
            model['seal_paths']=[str(native_directory(plan['base'],model['key'],i)/'COMPLETE') for i in range(4)]
    require(plan['models']==expected,'Recovery changes weights, model scope, inputs, or fixed output routing')
    require({k:v for k,v in plan['controllers'].items() if k!='native'}=={k:v for k,v in old['controllers'].items() if k!='native'},'Recovery changes response producer protocol')
    native=plan['controllers']['native'];base=Path(plan['base'])
    require(native==dict(directory=str(base/'runs/campaign/source_native_execution_v3'),plan_path=str(base/'runs/campaign/source_native_plan_v3.json'),
                        plan_sha256=sha(base/'runs/campaign/source_native_plan_v3.json')),'Wrong recovered producer route')
    validate_native_plan(read(native['plan_path']),base)


def verify_mapping(plan):
    base=Path(plan['base']);directory=base/'runs/source_native_v3';mapping=read(directory/'producer_mapping.json');marker=read(directory/'COMPLETE.json')
    require(mapping['schema']==marker['schema']=='source_native_matched30000_recovery_v3_mapping' and mapping['status']=='PASS' and marker['status']=='PASS', 'V3 hybrid mapping not complete')
    require(marker['files_sha256']['producer_mapping.json']==sha(directory/'producer_mapping.json') and set(mapping['models'])==set(engine.NATIVE_KEYS),'V3 producer mapping scope differs')
    require(set(marker['files_sha256'])=={'producer_mapping.json','REUSED_BASE_COMPLETE.json'} and all(sha(directory/n)==h for n,h in marker['files_sha256'].items()),'Changed hybrid mapping payload')
    require(mapping['plan_sha256']==plan['controllers']['native']['plan_sha256'] and mapping['n_questions_per_model']==30000 and
            mapping['same_compiled_UID_native_options_T1_recipe'] is True and mapping['old_V2_failures_not_relabelled'] is True and mapping['test_labels_read'] is False and
            mapping['registration_sha256']==sha(directory/'registration.json'),'Mapping is not the registered unchanged cohort')
    reused=read(directory/'REUSED_BASE_COMPLETE.json')
    require(reused['status']=='PASS' and reused['n_rows']==30000 and reused['policy']=='base' and reused['implementation']=='native_v2_reused' and
            reused['shards']==mapping['models']['decider_v8_zero']['shards'] and reused['test_labels_read'] is False,'Reused V2 base is not the fully adopted four-shard policy')
    for name,h in mapping['source_sha256'].items():require(sha(name)==h,'Changed native mapping implementation')
    compiled=base/'runs/native_source_test_main30000';ready=read(compiled/'READY.json')
    for key,spec in mapping['models'].items():
        require(len(spec['shards'])==4 and {s['index'] for s in spec['shards']}==set(range(4)) and spec['n_rows']==30000 and
                spec['policy']==('base' if key=='decider_v8_zero' else key) and spec['implementation']==('native_v2_reused' if key=='decider_v8_zero' else 'native_v3'),'Incomplete or mislabelled hybrid model shards')
        for shard in spec['shards']:
            i=shard['index'];folder=native_directory(base,key,i);require(Path(shard['directory'])==folder,'Mapping points to another output')
            seal=read(folder/'COMPLETE');cfg=read(folder/'run_config.json')
            require(seal['schema']==cfg['schema']==NATIVE_SCHEMAS[key] and seal['status']=='PASS' and seal['n_rows']==7500 and seal['n_failures']==0 and
                    cfg['model']==next(m['expected_model'] for m in plan['models'] if m['key']==key) and cfg['production_result_eligible'] is True,'Wrong or incomplete native policy output')
            require(sha(folder/'COMPLETE')==shard['complete_sha256'] and sha(folder/'run_config.json')==seal['files_sha256']['run_config.json'],'Changed hybrid native seal/config')
            require(cfg['input']['root_ready_sha256']==sha(compiled/'READY.json') and cfg['input']['shard_ready_sha256']==ready['shards'][i]['ready_sha256'] and
                    cfg['input']['root_complete_sha256']==sha(compiled/'COMPLETE.json') and cfg['input']['compiled_root']==str(compiled) and cfg['input']['shard_index']==i and cfg['input']['cohort_rows']==30000 and
                    cfg['input']['assigned_rows']==7500 and seal['assigned_uids_sha256']==cfg['input']['assigned_uids_sha256'], 'Native policy has another fixed UID cohort')
            require(cfg['temperature']==1 and cfg['calibration']=='none' and cfg['constant_structural_gold']==0 and cfg['test_labels_read'] is False,'Native scoring/GT contract changed')
            validate_native_config(cfg,seal,key,base)
            require(shard['n_rows']==7500 and shard['assigned_uids_sha256']==cfg['input']['assigned_uids_sha256'] and
                    shard['source_implementation_schema']==cfg['schema'] and shard['model']==cfg['model'] and
                    shard['producer_complete_sha256']==shard['complete_sha256'] and shard['config_sha256']==sha(folder/'run_config.json') and
                    shard['prediction_sha256']==seal['files_sha256']['predictions.jsonl'],'Hybrid mapping does not bind actual producer identities')
            verify_stage_proof(base,key,i,shard,plan,smoke=False)
    smoke=mapping['new_smokes_same_ROOT_data_guard'];require(set(smoke)==set(engine.NATIVE_KEYS),'Missing real guarded V3 validation probes')
    for key,record in smoke.items():
        folder=directory/'smoke'/key;cfg=read(folder/'run_config.json');seal=read(folder/'COMPLETE')
        require(Path(record['directory'])==folder and seal['status']=='PASS' and seal['n_rows']==3 and seal['n_failures']==0 and
                cfg['schema']==NATIVE_SCHEMAS['sft4375'] and cfg['production_result_eligible'] is False and cfg['test_labels_read'] is False and
                str(ROOT/'data') in cfg['guard_forbidden_paths'] and
                cfg['model']==next(m['expected_model'] for m in plan['models'] if m['key']==key) and sha(folder/'COMPLETE')==record['complete_sha256'] and
                sha(folder/'run_config.json')==seal['files_sha256']['run_config.json'],'Real guarded V3 smoke differs or is incomplete')
        validate_native_config(cfg,seal,key,base,smoke=True)
        verify_stage_proof(base,key,0,record,plan,smoke=True)
    return mapping


def validate_native_config(cfg,seal,key,base,*,smoke=False):
    audit=read(Path(base)/'runs/source_native_v3/ADAPTER_CPU_READY.json')
    expected=audit['source_sha256']
    if key=='decider_v8_zero' and not smoke:expected={p:h for p,h in expected.items() if Path(p).name!='native_decider_adapter_v3.py'}
    require(cfg['source_sha256']==expected and seal['config_sha256']==engine.jhash(cfg),'Native source version or config content identity differs')
    require(cfg['batch_rows']==2 and cfg['batch_tokens']==16384 and cfg['forward_fields']==['input_ids','attention_mask','slot_idx','slot_batch','nopts'],'Native inference math/batching recipe changed')
    if key!='decider_v8_zero' or smoke:
        aliases=isolated(producer.verify_aliases,{'sha':sha,'BASE_CONFIG_SHA':CONFIG_SHA})(cfg['peft_legacy_base_config_aliases'],audit['exact_aliases'])
        require(str(ROOT/'data') in cfg['guard_forbidden_paths'] and all(cfg['guard_approved_exact_files_sha256'].get(a['legacy_base_config'])==CONFIG_SHA and
                str(Path(a['legacy_base_config']).parent) not in cfg['guard_approved_exact_files_sha256'] for a in aliases.values()),'V3 production no longer uses the narrowly approved guarded config aliases')


def verify_stage_proof(base,key,index,record,plan,*,smoke):
    old=key=='decider_v8_zero' and not smoke
    execution=Path(base)/'runs/campaign'/('source_native_execution_v2' if old else 'source_native_execution_v3')
    stage_key='smoke_'+key if smoke else f'infer_{key}_{index}'
    marker=execution/'stages'/stage_key/'COMPLETE.json';state=read(marker)
    source_plan=Path(base)/'runs/campaign'/('source_native_plan_v2.json' if old else 'source_native_plan_v3.json')
    specification=next(s for s in read(source_plan)['stages'] if s['key']==stage_key)
    require(record['controller_stage_complete']==str(marker) and record['controller_complete_sha256']==sha(marker) and
            state['status']=='PASS' and state['key']==stage_key and state['plan_sha256']==sha(source_plan) and
            state['attempt']['exit_code']==0 and state['attempt']['exit_code_observed'] is True and
            state['attempt']['argv']==specification['argv'] and state['stage_sha256']==engine.jhash(specification),'Hybrid producer lacks exact observed-exit0 provenance')


def readiness_full(plan):
    state=engine.readiness(plan)
    if not state['ready']:return state
    require(all(s['status']=='PASS' for s in state['controllers'].values()),'A producer failed: recover it; do not shrink required source scope to NA')
    verify_mapping(plan);return state


class ModelIntegrityFailure(BaseException):
    """Escape the frozen engine's optional-model Exception→NA fallback."""


def copy_model_required(model,*args,**kwargs):
    try:
        result,evidence=engine.copy_model(model,*args,**kwargs)
        expected={model['key']+'_'+d if model['kind']=='native' else model['key'] for d in model['domains']}
        require({r['key'] for r in result}==expected and len(result)==len(expected),'Required model derivative registry incomplete')
        return result,evidence
    except Exception as exc:raise ModelIntegrityFailure(str(exc)) from exc


def run(out,append=True):
    out=Path(out);plan=verify_plan(out)
    state=readiness_full(plan)
    if not state['ready']:return dict(status='WAITING',controllers=[k for k,v in state['controllers'].items() if not v['terminal']])
    if (out/'availability.json').exists():
        available=read(out/'availability.json');registry=read(out/'registry.json')
        require(set(available['models'])==set(engine.NATIVE_KEYS)|set(engine.CONTROL_KEYS) and all(x['available'] for x in available['models'].values()) and len(registry['entries'])==10,'Incomplete required source registry cannot be resumed as optional NA')
    implementation,_=presentation_run()
    try:result=isolated(implementation,{'verify_plan':verify_plan,'readiness':readiness_full,'copy_model':copy_model_required})(out,root=ROOT,append=append)
    except ModelIntegrityFailure as exc:raise ValueError('Required model integrity failed; recovery scope cannot shrink to NA: '+str(exc)) from exc
    if result['status']=='WAITING':return result
    require(result['status']=='PASS' and result['eligible_models']==7 and result['registry_entries']==10 and result['registered_models']==7,
            'Recovery is not fulfilled until all original source models truly complete')
    stable(out/'RECOVERY_COMPLETE.json',dict(schema=REG_SCHEMA+'_complete',status='PASS',implementation_revision=REVISION,
        aggregate_complete_sha256=sha(out/'COMPLETE.json'),registration_sha256=sha(out/'recovery_registration.json'),
        mapping_sha256=sha(Path(plan['base'])/'runs/source_native_v3/producer_mapping.json'),registry_entries=10,eligible_models=7,
        files_sha256={**{n:sha(out/n) for n in ('COMPLETE.json','recovery_registration.json')},
            **{str(Path(plan['base'])/'runs/source_native_v3'/n):sha(Path(plan['base'])/'runs/source_native_v3'/n) for n in ('producer_mapping.json','COMPLETE.json')}}))
    return result


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=('prepare','once','watch'));p.add_argument('--base',type=Path,default=BASE);p.add_argument('--out',type=Path)
    p.add_argument('--poll-seconds',type=float,default=30);a=p.parse_args(argv);out=(a.out or a.base/'runs/source_main_supplement_recovery_v3').resolve()
    require(0<a.poll_seconds<=30,'Poll interval at most30s')
    if a.mode=='prepare':prepare(a.base,out);print('PREPARED');return
    with (out/'supplement.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            try:result=run(out)
            except Exception as exc:
                atomic(out/'ERROR.json',dict(schema=REG_SCHEMA+'_error',status='FAIL',type=type(exc).__name__,message=str(exc)));raise
            print(__import__('json').dumps({k:result[k] for k in ('status','eligible_models','registry_entries','controllers') if k in result}),flush=True)
            if a.mode!='watch' or result['status']!='WAITING':return
            time.sleep(a.poll_seconds)


if __name__=='__main__':main()
