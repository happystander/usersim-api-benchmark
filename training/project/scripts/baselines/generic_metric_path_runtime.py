#!/usr/bin/env python3
"""Registered metadata-only execution repair of generic-control metric paths.

Old V2 scientific recipes/PREPARED files remain immutable inputs. The same
outputs/schemas acquire explicit runtime provenance. Only driver-directory to
semantic-model routing changes; producer computations and old globals do not.
"""
from __future__ import annotations
import argparse
import ast
from contextlib import contextmanager
import copy
import fcntl
import hashlib
import inspect
import json
import os
from pathlib import Path
from types import SimpleNamespace
import sys
import time
import finalize_baseline_stories_v2 as master
import compose_baseline_scientific_results_v2 as science
from recovery_consumer_runtime import isolated
from append_external_report import append_report

ROOT=master.ROOT;BASE=master.BASE
OUT=BASE/'runs/generic_metric_path_runtime_20261023'
SCHEMA='generic_metric_driver_path_execution_v1'
ROUTES={'qwen3_reranker_06b':'qwen3_06b','bge_reranker_v2_m3':'bge_m3'}
REPOS={'qwen3_06b':('Qwen/Qwen3-Reranker-0.6B','e61197ed45024b0ed8a2d74b80b4d909f1255473'),
 'bge_m3':('BAAI/bge-reranker-v2-m3','953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e')}
COUNTS={'amazon_industrial':4533,'amazon_games':6142,'amazon_office':4866}
RAW_ATTEMPTS=[];GUARD_ACTIVE=False;GUARD_INSTALLED=False
read,sha,require,stable,atomic=master.read,master.digest,master.require,master.stable,master.atomic


def guard(event,args):
 if GUARD_ACTIVE and event=='open' and args and isinstance(args[0],(str,bytes,os.PathLike)):
  p=Path(os.fsdecode(args[0])).resolve()
  if p.suffix in master.RAW_SUFFIXES:
   RAW_ATTEMPTS.append(str(p));raise PermissionError('Generic path runtime forbids raw data or weights')


@contextmanager
def raw_guard():
 global GUARD_ACTIVE,GUARD_INSTALLED
 if not GUARD_INSTALLED:sys.addaudithook(guard);GUARD_INSTALLED=True
 old=GUARD_ACTIVE;GUARD_ACTIVE=True
 try:yield
 finally:GUARD_ACTIVE=old


def source_identity():
 return {**master.source_identity(),**science.source_identity(),str(Path(__file__).resolve()):sha(__file__)}


def scope_outputs(base):
 r=Path(base)/'runs'
 return {'master':r/'final_stories_v2','scientific':r/'scientific_results_v2'}


def generic_paths(base):
 return {str(Path(base)/'runs/reranker_controls/metrics'/driver/domain/variant/'metrics.json'):(semantic,domain,variant)
  for semantic,driver in ROUTES.items() for domain in COUNTS for variant in ('A','C')}


def verify_producer_plan(base):
 p=Path(base)/'runs/reranker_controls/plan.json';plan=read(p);models=plan['protocol']['models']
 require(set(models)==set(REPOS),'Unknown producer driver/model scope')
 for driver,(repo,revision) in REPOS.items():require(models[driver]['repo']==repo and models[driver]['revision']==revision,'Producer public model identity changed')
 actual={}
 for stage in plan['stages']:
  if stage['key'].startswith('score_'):
   argv=stage['argv'];directory=Path(argv[argv.index('--out')+1]);path=str(directory/'metrics.json')
   require(path in generic_paths(base) and stage['resource']=='cpu' and Path(argv[2]).name=='score_fixed_tiger_controls.py' and
    argv[argv.index('--resamples')+1]=='2000' and str(directory/'COMPLETE') in stage['complete_files'] and path in stage['complete_files'],'Unexpected producer metric path/scientific score recipe')
   require(path not in actual,'Duplicate producer metric output');actual[path]=generic_paths(base)[path]
 require(actual==generic_paths(base),'Producer must declare all12 exact original metric destinations')
 return p


def prepare(base=BASE,out=OUT):
 base,out=Path(base).resolve(),Path(out).resolve();require(out.is_relative_to(base),'Runtime registration must stay on data3')
 outputs=scope_outputs(base);recipes={}
 for scope,directory in outputs.items():
  require(not any((directory/n).exists() for n in ('COMPLETE.json','REVIEW_READY.json','index.json','results.json','report.md')),'Cannot adopt an existing old final artifact')
  if scope=='master':master.verify_recipe(directory)
  else:science.verify_recipe(directory)
  recipes[scope]={str(directory/n):sha(directory/n) for n in ('recipe.json','PREPARED.json')}
 producer=verify_producer_plan(base)
 reg=dict(schema=SCHEMA,status='REGISTERED_NOT_EXECUTED',base=str(base),out=str(out),outputs={k:str(v) for k,v in outputs.items()},
  original_recipe_evidence=recipes,source_sha256=source_identity(),producer_plan=dict(path=str(producer),sha256=sha(producer)),
  semantic_model_to_driver_directory=ROUTES,exact_metric_paths=generic_paths(base),
  scientific_protocol_changed=False,only_metric_path_lookup_changes=True,original_recipe_bytes_preserved=True,
  no_global_monkeypatch=True,no_GPU_score_CI_or_model_change=True,old_outputs_and_schemas_preserved=True,
  collector_route_equivalence=collector_equivalence(),canonical_append_anchors_preserved=True)
 # Tuples become lists in JSON; registration representation is canonical JSON.
 reg=json.loads(json.dumps(reg,ensure_ascii=False))
 stable(out/'registration.json',reg);stable(out/'PREPARED.json',dict(schema=SCHEMA+'_prepared',status='PASS',registration_sha256=sha(out/'registration.json'),source_sha256=source_identity(),no_task_launched=True))
 return reg


def verify_registration(path):
 path=Path(path).resolve();reg=read(path);prepared=read(path.parent/'PREPARED.json')
 require(reg['schema']==SCHEMA and prepared['schema']==SCHEMA+'_prepared' and prepared['status']=='PASS' and
  prepared['registration_sha256']==sha(path) and prepared['source_sha256']==reg['source_sha256']==source_identity(),'Runtime registration/source changed')
 base=Path(reg['base']);require(path.parent==Path(reg['out']) and path.parent.is_relative_to(base) and
  reg['outputs']=={k:str(v) for k,v in scope_outputs(base).items()} and reg['semantic_model_to_driver_directory']==ROUTES and
  reg['exact_metric_paths']==json.loads(json.dumps(generic_paths(base))) and reg['collector_route_equivalence']==collector_equivalence() and
  reg['scientific_protocol_changed'] is False and reg['only_metric_path_lookup_changes'] is True,'Unregistered execution output/path/scientific change')
 producer=verify_producer_plan(base);require(reg['producer_plan']=={'path':str(producer),'sha256':sha(producer)},'Registered producer plan changed')
 for scope,directory in scope_outputs(base).items():
  require(set(reg['original_recipe_evidence'][scope])=={str(directory/n) for n in ('recipe.json','PREPARED.json')},'Original recipe evidence set changed')
  for p,h in reg['original_recipe_evidence'][scope].items():require(sha(p)==h,'Frozen original recipe/PREPARED changed')
  if scope=='master':master.verify_recipe(directory)
  else:science.verify_recipe(directory)
 return reg


def execution_evidence(path,reg):
 return {**reg['source_sha256'],str(Path(path).resolve()):sha(path),str(Path(path).parent/'PREPARED.json'):sha(Path(path).parent/'PREPARED.json'),reg['producer_plan']['path']:reg['producer_plan']['sha256']}


def provenance(path,reg):
 return dict(implementation_revision=SCHEMA,execution_registration=dict(path=str(Path(path).resolve()),sha256=sha(path)),
  runtime_source_sha256=reg['source_sha256'],legacy_scientific_recipes_preserved=True,metric_path_routes=ROUTES,
  statistical_or_model_change=False)


def validate_generic_coverage(summary,directory):
 directory=Path(directory).resolve();base=directory.parents[2];parent=directory.parent
 require(summary['plan_sha256']==sha(parent/'plan.json'),'Generic summary does not bind registered producer plan')
 verify_producer_plan(base)
 models={'tiger','decider_sft4375','decider_joint_rl4',*ROUTES}
 expected={(d,v,m) for d in COUNTS for v in ('A','C') for m in models};rows=summary['rows']
 keys=[(r['domain'],r['variant'],r['model']) for r in rows]
 require(len(keys)==len(expected) and set(keys)==expected and all(r['n']==COUNTS[r['domain']] for r in rows),'Generic fixed5model/fullcohort Cartesian changed')
 paths=generic_paths(base)
 require({str(Path(p).resolve()) for p in summary['metrics_evidence']}==set(paths),'Generic summary must use all12 registered real driver paths')
 for path,(model,domain,variant) in paths.items():
  data=read(path)
  require(data['schema']=='generic_fixed_tiger_comparison_v1' and data['status']=='PASS' and data['domain']==domain and data['variant']==variant and data['split']=='test' and
   data['generic_control']==model and data['n_questions']==COUNTS[domain] and data['metric_unit']=='author_sid_exact_match' and data['pool_recall_invariant'] is True,'Generic real path/model/cohort identity changed')


def deep_component(spec,verifier,base,root):
 if spec['key']=='generic_rerank':return isolated(master.prior.deep_component,{'validate_generic_coverage':validate_generic_coverage})(spec,verifier,base,root)
 return master.deep_component(spec,verifier,base,root)


def indexer_api():
 # A private attribute namespace, never edits the imported frozen module.
 return SimpleNamespace(**{**vars(master),'deep_component':deep_component})


def collect(base,sources,details):
 api=indexer_api()
 def rows(s,path,*args,**kw):return isolated(science.prior.response_rows,{'indexer':api})(s,science._mapped(base,path),*args,**kw)
 def cis(s,path,*args,**kw):return isolated(science.prior.response_ci_rows,{'indexer':api})(s,science._mapped(base,path),*args,**kw)
 return isolated(collect_tables,{**science.prior.collect.__globals__,'indexer':api,'response_rows':rows,'response_ci_rows':cis,'generic_paths':generic_paths})(base,sources,details)


def collector_equivalence():
 before=ast.parse(inspect.getsource(science.prior.collect)).body[0]
 after=ast.parse(inspect.getsource(collect_tables)).body[0];after.name=before.name
 def assignment(tree):return [(i,n) for i,n in enumerate(tree.body) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='expected_paths' for t in n.targets)]
 a,b=assignment(before),assignment(after);require(len(a)==len(b)==1,'Collector route must replace exactly one assignment')
 require(ast.dump(b[0][1].value,include_attributes=False)==ast.dump(ast.parse('generic_paths(base)',mode='eval').body,include_attributes=False),'Unknown replacement collector expression')
 after.body[b[0][0]]=copy.deepcopy(a[0][1]);require(ast.dump(before,include_attributes=False)==ast.dump(after,include_attributes=False),'Collector changed beyond12 path routing')
 return dict(original_source_sha256=sha(science.prior.__file__),changed_assignment='expected_paths = generic_paths(base)',other_AST_identical=True,no_metrics_or_CI_recomputed=True)


def status(path,scope):
 reg=verify_registration(path);out=Path(reg['outputs'][scope])
 return reg,(master.status(out)[1] if scope=='master' else science.gate(out)[2])


def note():return '\n技术执行登记：保留原V2科学recipe/PREPARED和输出schema；仅将通用控制语义ID映射到已注册producer的真实目录qwen3_06b/bge_m3。所有来源JSONpointer使用真实路径；没有更改模型、样例、指标或配对区间。新增运行源与执行登记封存在最终证据中。\n'


def check_existing(out,schema,path,reg):
 marker=read(out/'COMPLETE.json');require(marker['schema']==schema and marker['status'] in ('PASS','PARTIAL') and
  all(marker[k]==v for k,v in provenance(path,reg).items()),'Existing output was not produced by this registered runtime')
 require(marker['recipe_sha256']==sha(out/'recipe.json') and all(marker['evidence_sha256'].get(p)==h for p,h in execution_evidence(path,reg).items()),'Completed runtime/registration evidence or original recipe binding missing')
 payload=read(out/('index.json' if schema==master.SCHEMA else 'results.json'))
 require(payload['schema']==schema and payload['recipe_sha256']==marker['recipe_sha256'] and payload['status']==payload['planned_scope_status']==marker['status'] and
  all(payload.get(k)==v for k,v in provenance(path,reg).items()),'Completed payload runtime/scientific identity differs')
 verifier=master.Verifier(reg['base'],read(out/'recipe.json')['canonical_root'])
 verifier.seal(out,schema=schema,statuses=('PASS','PARTIAL'))
 recipe=master.verify_recipe(scope_outputs(reg['base'])['master'])
 details=[deep_component(s,verifier,reg['base'],recipe['canonical_root']) for s in recipe['components']]
 require(marker['component_seals_sha256']=={x['key']:x['marker_sha256'] for x in details},'Completed producer seals changed')
 require(marker['status']==('PARTIAL' if any(x['scientific_status']!='PASS' for x in details) else 'PASS'),'Completed execution upgraded scientific PARTIAL')
 master.supplementary(verifier,reg['base'])
 master.validate_append(verifier,out/'report.md',out/'append_transaction',master.ANCHOR if schema==master.SCHEMA else science.ANCHOR,recipe['canonical_root'])
 return marker


def finalize_master(path,reg,state,append):
 out=Path(reg['outputs']['master']);recipe=master.verify_recipe(out)
 if (out/'COMPLETE.json').exists():return check_existing(out,master.SCHEMA,path,reg)
 if state['status']!='READY':return state
 verifier=master.Verifier(recipe['base'],recipe['canonical_root']);details=[deep_component(s,verifier,recipe['base'],recipe['canonical_root']) for s in recipe['components']]
 supplements=master.supplementary(verifier,recipe['base']);scientific='PARTIAL' if any(x['scientific_status']!='PASS' for x in details) else 'PASS'
 historical='PARTIAL' if supplements['existing_rerank']['actual_item_sft_missing'] else 'PASS';runtime=provenance(path,reg)
 index=dict(schema=master.SCHEMA,status=scientific,planned_scope_status=scientific,historical_comparison_coverage=historical,
  completion_scope='All six preregistered reports verified; historical missing comparisons remain explicit',recipe_sha256=sha(out/'recipe.json'),components=details,supplementary=supplements,
  no_new_scoring=True,no_test_selection=True,scientific_boundaries=list(master.SCIENCE_BOUNDARIES),
  verification=dict(verified_sha256=verifier.verified,inherited_evidence=verifier.inherited,direct_raw_stream_sha256=verifier.direct_raw,raw_rows_decoded=0,transitive_raw_independently_rehashed=False),**runtime)
 stable(out/'index.json',index);write_report(out,master.report_text(index)+note())
 if not append:return review_marker(out,master.SCHEMA,scientific,('index.json','report.md'),runtime)
 evidence={str(out/n):sha(out/n) for n in ('recipe.json','PREPARED.json','index.json','report.md')}
 evidence.update({d['marker']:d['marker_sha256'] for d in details})
 for rel in ('comparison_history/COMPLETE','secondary_existing_results/COMPLETE.json','audits/source_sampling_semantics.json'):evidence[str(Path(recipe['base'])/'runs'/rel)]=sha(Path(recipe['base'])/'runs'/rel)
 evidence.update(execution_evidence(path,reg));append_report(out/'report.md',master.ANCHOR,master.TITLE,evidence,out/'append_transaction',root=recipe['canonical_root'],allowed_base=recipe['base'])
 master.validate_append(verifier,out/'report.md',out/'append_transaction',master.ANCHOR,recipe['canonical_root'])
 marker=dict(schema=master.SCHEMA,status=scientific,planned_scope_status=scientific,historical_comparison_coverage=historical,recipe_sha256=sha(out/'recipe.json'),appended_to_exp_res=True,
  component_seals_sha256={x['key']:x['marker_sha256'] for x in details},files_sha256={n:sha(out/n) for n in ('recipe.json','PREPARED.json','index.json','report.md','append_transaction/audit.json')},
  evidence_sha256=evidence,no_new_scoring=True,no_test_selection=True,**runtime)
 stable(out/'COMPLETE.json',marker);return marker


def write_report(out,text):
 p=Path(out)/'report.md'
 if p.exists():require(p.read_text()==text,'Immutable repaired report changed')
 else:p.write_text(text)


def review_marker(out,schema,scientific,names,runtime):
 marker=dict(schema=schema+'_review',status='REVIEW_READY',scientific_status=scientific,files_sha256={n:sha(out/n) for n in names},canonical_append_performed=False,**runtime)
 stable(out/'REVIEW_READY.json',marker);return marker


def finalize_scientific(path,reg,state,append):
 out=Path(reg['outputs']['scientific']);recipe,index= science.verify_recipe(out)
 if (out/'COMPLETE.json').exists():return check_existing(out,science.SCHEMA,path,reg)
 if state['status']!='READY':return state
 verifier=master.Verifier(recipe['base'],recipe['canonical_root']);details=[deep_component(s,verifier,recipe['base'],recipe['canonical_root']) for s in index['components']]
 supplements=master.supplementary(verifier,recipe['base']);sources=science.Sources(verifier);tables,copies=collect(recipe['base'],sources,details)
 scientific='PARTIAL' if any(x['scientific_status']!='PASS' for x in details) else 'PASS';runtime=provenance(path,reg)
 result=dict(schema=science.SCHEMA,status=scientific,planned_scope_status=scientific,historical_comparison_coverage='PARTIAL' if supplements['existing_rerank']['actual_item_sft_missing'] else 'PASS',
  recipe_sha256=sha(out/'recipe.json'),tables=tables,component_table_copies=copies,components=details,sources_sha256=sources.used,scientific_boundaries=list(master.SCIENCE_BOUNDARIES),
  raw_files_opened=RAW_ATTEMPTS,no_metric_or_CI_recomputation=True,no_test_selection=True,inherited_transitive_raw_evidence=verifier.inherited,**runtime)
 stable(out/'results.json',result);write_report(out,science.render(result)+note())
 if not append:return review_marker(out,science.SCHEMA,scientific,('results.json','report.md'),runtime)
 evidence={str(out/n):sha(out/n) for n in ('recipe.json','PREPARED.json','results.json','report.md')};evidence.update({x['marker']:x['marker_sha256'] for x in details});evidence.update(execution_evidence(path,reg))
 append_report(out/'report.md',science.ANCHOR,'用户模拟器与重排：完整数值与科学边界',evidence,out/'append_transaction',root=recipe['canonical_root'],allowed_base=recipe['base'])
 master.validate_append(verifier,out/'report.md',out/'append_transaction',science.ANCHOR,recipe['canonical_root'])
 marker=dict(schema=science.SCHEMA,status=scientific,planned_scope_status=scientific,historical_comparison_coverage=result['historical_comparison_coverage'],recipe_sha256=sha(out/'recipe.json'),appended_to_exp_res=True,
  component_seals_sha256={x['key']:x['marker_sha256'] for x in details},files_sha256={n:sha(out/n) for n in ('recipe.json','PREPARED.json','results.json','report.md','append_transaction/audit.json')},evidence_sha256=evidence,**runtime)
 stable(out/'COMPLETE.json',marker);return marker


def finalize(path,scope,append=False):
 with raw_guard():
  reg,state=status(path,scope);require(scope in ('master','scientific'),'Unknown scope')
  result=(finalize_master if scope=='master' else finalize_scientific)(path,reg,state,append)
  require(not RAW_ATTEMPTS,'Runtime attempted raw data read');return result


def main(argv=None):
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=('prepare','status','finalize','watch'));p.add_argument('--base',type=Path,default=BASE);p.add_argument('--out',type=Path,default=OUT)
 p.add_argument('--registration',type=Path,default=OUT/'registration.json');p.add_argument('--scope',choices=('master','scientific'));p.add_argument('--append',action='store_true');p.add_argument('--poll-seconds',type=float,default=30);a=p.parse_args(argv)
 require(0<a.poll_seconds<=30,'Poll at most30seconds')
 if a.mode=='prepare':
  with raw_guard():prepare(a.base,a.out)
  print('PREPARED');return 0
 require(a.scope is not None,'Explicit execution scope required')
 with raw_guard():reg=verify_registration(a.registration)
 out=Path(reg['outputs'][a.scope]);lockname='master.lock' if a.scope=='master' else 'compose.lock'
 with (out/lockname).open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  while True:
   try:
    with raw_guard():result=status(a.registration,a.scope)[1] if a.mode=='status' else finalize(a.registration,a.scope,a.append)
   except Exception as exc:
    atomic(Path(reg['out'])/(a.scope+'_ERROR.json'),dict(schema=SCHEMA+'_error',status='FAIL',type=type(exc).__name__,message=str(exc)));raise
   print(json.dumps({k:result[k] for k in ('status','waiting_for','needs_recovery') if k in result}),flush=True)
   if a.mode!='watch' or result['status']!='WAITING':return 1 if result['status']=='NEEDS_RECOVERY' else 0
   time.sleep(a.poll_seconds)


# The following collector is the frozen V1 collector, with exactly its one
# expected_paths assignment replaced by generic_paths(base). See AST receipt.


def collect_tables(base,sources,component_details):
    r=Path(base)/'runs';tables={};ci=[]
    primary=r/'finalization/comparison/comparison.json'
    tables['ood_domains']=response_rows(sources,primary,'ood7',[(k,k) for k in OOD_MODELS],domains=DOMAINS)
    tables['ood_tasks']=response_rows(sources,primary,'ood7',[(k,k) for k in OOD_MODELS],task_specs=TASKS)
    tables['source_full_controls']=[]
    for domain,n in [('kuaisar',196165),('movielens',10000)]:
        tables['source_full_controls']+=response_rows(sources,primary,'source_full',[(m+'_'+domain,m+'_'+domain) for m in ('din','kuaisim_response')],domains={domain:n})
    matched=r/'source_main_supplement_recovery_v2/comparison/comparison.json';tables['source_matched']=[];tables['source_matched_tasks']=[]
    for domain,n in [('kuaisar',20000),('movielens',10000)]:
        tables['source_matched']+=response_rows(sources,matched,'matched30000',[(m,m+'_'+domain) for m in SOURCE_MODELS],domains={domain:n})
        tables['source_matched_tasks']+=response_rows(sources,matched,'matched30000',[(m,m+'_'+domain) for m in SOURCE_MODELS],task_specs={k:v for k,v in SOURCE_TASKS.items() if v[0]==domain})
    diag=r/'finalization/exclude_known_event_overlap/comparison/comparison.json'
    tables['mind3999_primary']=response_rows(sources,diag,'mind3999',[(k,k) for k in ('decider_v8_zero','sft4375','joint_rl4','usermirrorer_direct','usermirrorer_reasoning')],domains={'mind':3999})
    parent=r/'parent_supplement/comparison/comparison.json';pdiag=r/'parent_supplement/exclude_known_event_overlap/comparison/comparison.json'
    tables['parent_domains']=response_rows(sources,parent,'parent_weight_full31695',[(k,k) for k in PARENT_MODELS],domains=DOMAINS)
    tables['parent_mind3999']=response_rows(sources,pdiag,'parent_weight_mind3999',[(k,k) for k in PARENT_MODELS],domains={'mind':3999})
    tables['parent_tasks']=response_rows(sources,parent,'parent_weight_full31695',[(k,k) for k in PARENT_MODELS],task_specs=TASKS)
    for path,scope in [(primary,'primary_full'),(matched,'source_matched'),(diag,'mind3999_primary'),(parent,'parent_full'),(pdiag,'mind3999_parent')]:
        ci+=response_ci_rows(sources,path,scope)
    tables['proper_ci']=proper_rows(sources,base)
    tables['ce_response'],ce_ci,tables['ce_ranking']=ce_rows(sources,base);ci+=ce_ci
    tables['response_ci']=ci
    inventory_path=r/'secondary_existing_results/inventory.json';inventory=sources.load(inventory_path,'existing_joint_rl4_secondary_results_inventory_v1')
    tables['rerank_sid_group']=[];tables['rerank_actual_item']=[]
    for i,row in enumerate(inventory['rows']):
        indexer.require(row['metric_unit'] in ('author_sid_exact_match','exact_catalog_item_id') and
                        (row['retriever']=='tiger')==(row['metric_unit']=='author_sid_exact_match'),'Unknown or mixed SID/actual-item metric unit')
        panel='rerank_sid_group' if row['metric_unit']=='author_sid_exact_match' else 'rerank_actual_item'
        for model,values in [('retriever',row['baseline']),('joint_rl4',row['joint_rl4']),('sft4375',row['sft4375'].get('metrics'))]:
            tables[panel].append(dict(scope=panel,retriever=row['retriever'],domain=row['domain'],variant=row['rank_hint_variant'],model=model,
                metric_unit=row['metric_unit'],n_questions=row['n_questions'],status='PASS' if values else 'NA',
                values={k:nullable(values.get(k)) if values else None for k in RANK_KEYS},
                reason=None if values else row['sft4375'].get('reason','Same-pool SFT not available'),source=sources.origin(inventory_path,'/rows/'+str(i)),
                stored_joint_minus_retriever_ci=row['paired_ci_joint_minus_retriever'],stored_joint_minus_sft_ci=row['paired_ci_joint_minus_sft']))
    generic_path=r/'reranker_controls/report/summary.json';generic=sources.load(generic_path,'generic_fixed_tiger_final_report_v1')
    tables['generic_rerank']=[dict(scope='generic_rerank',model=row['model'],domain=row['domain'],variant=row['variant'],metric_unit='author_sid_group',n_questions=row['n'],
        status='PASS' if row['ndcg_at_10'] is not None else 'NA',values={k:nullable(row[k]) for k in RANK_KEYS},source=sources.origin(generic_path,'/rows/'+str(i))) for i,row in enumerate(generic['rows'])]
    tables['generic_rerank_ci']=[]
    expected_paths=generic_paths(base)
    indexer.require({str(Path(p).resolve()) for p in generic['metrics_evidence']}==set(expected_paths),'Missing fixed generic CI source cohort')
    for path,(model,domain,variant) in expected_paths.items():
        metric=sources.load(path,'generic_fixed_tiger_comparison_v1')
        indexer.require(sources.used[path]==generic['metrics_evidence'][path]['sha256'] and metric['status']=='PASS' and
            metric['domain']==domain and metric['variant']==variant and metric['split']=='test' and metric['generic_control']==model and
            metric['n_questions']==RANK_COUNTS[domain]['test'] and metric['metric_unit']=='author_sid_exact_match', 'Generic CI metadata cohort/identity differs')
        indexer.require(set(metric['delta_vs_tiger'])==set(metric['models'])-{'tiger'} and
            set(metric['control_minus_decider'])=={m for m in metric['models'] if m.startswith('decider_')}, 'Generic stored fixed contrast coverage differs')
        tables['generic_rerank_ci'].append(dict(control=model,domain=domain,variant=variant,n_questions=metric['n_questions'],metric_unit=metric['metric_unit'],
            delta_vs_tiger=metric['delta_vs_tiger'],control_minus_decider=metric['control_minus_decider'],source=sources.origin(path,'')))
    history=r/'comparison_history/comparison.json';tables['history_prior']=[]
    for domain,n in DOMAINS.items():
        if domain=='mind':continue
        tables['history_prior']+=response_rows(sources,history,'history_prior_v2',[(m,m+'_'+domain) for m in ('history','decider_v8_zero','sft4375','joint_rl4')],domains={domain:n})
    tables['history_prior'].append(metric_row('history_prior_v2','history','mind',None,4000,None,None,'Positive-only click history lacks a nonclick exposure denominator'))
    tables['response_ci']+=response_ci_rows(sources,history,'history_prior_v2')
    appendix=[]
    for detail in component_details:
        path=Path(detail['report']);key=str(path.resolve())
        indexer.require(key in sources.verifier.verified and indexer.digest(path)==sources.verifier.verified[key],'Unverified component report')
        blocks=markdown_tables(path.read_text());appendix.append(dict(component=detail['key'],path=key,sha256=sources.verifier.verified[key],tables=blocks,
            table_sha256=[hashlib.sha256(block.encode()).hexdigest() for block in blocks]))
    return tables,appendix


if __name__=='__main__':raise SystemExit(main())
