#!/usr/bin/env python3
"""Scientific tables for the registered native config-alias recovery.

Exact old fixed numerical panels/kernels, an explicit truthful source-path map,
and the new six-scope verifier. This module never scores or opens raw rows.
"""
from __future__ import annotations
import argparse
from contextlib import contextmanager
import fcntl
from pathlib import Path
import sys
import time
import compose_baseline_scientific_results as prior
import finalize_baseline_stories_v2 as indexer
from recovery_consumer_runtime import isolated

ROOT=indexer.ROOT;BASE=indexer.BASE
SCHEMA='usersim_scientific_results_composition_v2_native_config_recovery'
ANCHOR='usersim-final-scientific-results-20261023-native-config-recovery-v2'
OOD_MODELS=prior.OOD_MODELS;PARENT_MODELS=prior.PARENT_MODELS;SOURCE_MODELS=prior.SOURCE_MODELS
DOMAINS=prior.DOMAINS;TASKS=prior.TASKS;SOURCE_TASKS=prior.SOURCE_TASKS
RAW_ATTEMPTS=[]
GUARD_ACTIVE=False
GUARD_INSTALLED=False


def guard(event,args):
    if GUARD_ACTIVE and event=='open' and args and isinstance(args[0],(str,bytes)):
        p=Path(args[0].decode() if isinstance(args[0],bytes) else args[0])
        if p.suffix in indexer.RAW_SUFFIXES:
            RAW_ATTEMPTS.append(str(p));raise PermissionError('Scientific V2 composer cannot open raw rows, arrays or weights')


@contextmanager
def raw_guard():
    # A fresh hook closes over this module, never the already-used old module.
    global GUARD_ACTIVE,GUARD_INSTALLED
    if not GUARD_INSTALLED:sys.addaudithook(guard);GUARD_INSTALLED=True
    previous=GUARD_ACTIVE;GUARD_ACTIVE=True
    try:yield
    finally:GUARD_ACTIVE=previous


class Sources(prior.Sources):
    load=isolated(prior.Sources.load,{'indexer':indexer})
    origin=isolated(prior.Sources.origin,{'indexer':indexer})


def source_identity():
    return {**prior.source_identity(),**indexer.source_identity(),str(Path(__file__).resolve()):indexer.digest(__file__),
            str(Path(__file__).with_name('recovery_consumer_runtime.py')):indexer.digest(Path(__file__).with_name('recovery_consumer_runtime.py'))}


def source_path_map(base):
    root=Path(base)/'runs'
    return {str((root/'source_main_supplement_recovery_v2/comparison/comparison.json').resolve()):
            str((root/'source_main_supplement_recovery_v3/comparison/comparison.json').resolve())}


def prepare(base=BASE,out=None):
    base=Path(base).resolve();out=Path(out or base/'runs/scientific_results_v2').resolve();index_root=base/'runs/final_stories_v2'
    index=indexer.verify_recipe(index_root)
    indexer.require(out.is_relative_to(base) and out!=index_root,'Separate data3 scientific output required')
    recipe=dict(schema=SCHEMA+'_recipe',base=str(base),out=str(out),canonical_root=index['canonical_root'],index_directory=str(index_root),
        index_recipe_sha256=indexer.digest(index_root/'recipe.json'),index_prepared_sha256=indexer.digest(index_root/'PREPARED.json'),
        source_sha256=source_identity(),ood_models=list(OOD_MODELS),parent_models=list(PARENT_MODELS),source_models=list(SOURCE_MODELS),ood_domains=DOMAINS,
        task_counts={k:n for k,(_,_,n) in TASKS.items()},source_task_counts={k:n for k,(_,_,n) in SOURCE_TASKS.items()},epochs=[1,2,3,4],source_path_map=source_path_map(base),
        selection='All original fixed arms/cohorts/epochs; technical recovery only, never performance.',
        raw_policy='No raw SHA scans, labels/predictions parsing, weight reads, scoring, CI recomputation or fitting.',
        appendix='Original component tables copied byte-exact; old sampling prose not inherited; all origin paths remain their actual V3 producer paths.',append_anchor=ANCHOR)
    out.mkdir(parents=True,exist_ok=True);indexer.stable(out/'recipe.json',recipe)
    indexer.stable(out/'PREPARED.json',dict(schema=SCHEMA+'_prepared',status='PASS',recipe_sha256=indexer.digest(out/'recipe.json'),source_sha256=recipe['source_sha256']))
    return recipe


def verify_recipe(out):
    out=Path(out).resolve();p=indexer.read(out/'recipe.json');seal=indexer.read(out/'PREPARED.json');base=Path(p['base']);ir=base/'runs/final_stories_v2'
    indexer.require(p.get('schema')==SCHEMA+'_recipe' and seal.get('schema')==SCHEMA+'_prepared' and seal['status']=='PASS' and
        seal['recipe_sha256']==indexer.digest(out/'recipe.json') and p['source_sha256']==seal['source_sha256']==source_identity(),'Scientific V2 source/recipe changed')
    indexer.require(p['out']==str(out) and out.is_relative_to(base) and p['index_directory']==str(ir) and p['source_path_map']==source_path_map(base) and
        p['ood_models']==list(OOD_MODELS) and p['parent_models']==list(PARENT_MODELS) and p['source_models']==list(SOURCE_MODELS) and p['ood_domains']==DOMAINS and
        p['task_counts']=={k:n for k,(_,_,n) in TASKS.items()} and p['source_task_counts']=={k:n for k,(_,_,n) in SOURCE_TASKS.items()} and p['epochs']==[1,2,3,4] and p['append_anchor']==ANCHOR,'Changed V2 scientific scope or true source routing')
    index=indexer.verify_recipe(ir)
    indexer.require(indexer.digest(ir/'recipe.json')==p['index_recipe_sha256'] and indexer.digest(ir/'PREPARED.json')==p['index_prepared_sha256'] and index['canonical_root']==p['canonical_root'],'V2 index preregistration differs')
    return p,index


def _mapped(base,path):return Path(source_path_map(base).get(str(Path(path).resolve()),str(Path(path).resolve())))


def collect(base,sources,component_details):
    def rows(s,path,*args,**kwargs):return isolated(prior.response_rows,{'indexer':indexer})(s,_mapped(base,path),*args,**kwargs)
    def cis(s,path,*args,**kwargs):return isolated(prior.response_ci_rows,{'indexer':indexer})(s,_mapped(base,path),*args,**kwargs)
    return isolated(prior.collect,{'indexer':indexer,'response_rows':rows,'response_ci_rows':cis})(base,sources,component_details)


def render(result):
    return isolated(prior.render,{'indexer':indexer})(result)+'\n技术恢复：本版source表及其CI来自source_main_supplement_recovery_v3真实封存路径；v8保留V2完整输出，SFT/RL使用V3。CE通过显式V4注册使用V2精确配置guard评测器及对应评分/封存入口，四轮均绑定实际V4计划；训练阶段、权重、数据、T1概率计算和统计配方不变。原失败和未启动旧计划均保留，未以失败NA缩小原定范围。\n'


def gate(out):return isolated(prior.gate,{'SCHEMA':SCHEMA,'indexer':indexer,'verify_recipe':verify_recipe})(out)


def finalize(out,append=False):
    with raw_guard():
        return isolated(prior._finalize,dict(SCHEMA=SCHEMA,ANCHOR=ANCHOR,indexer=indexer,gate=gate,Sources=Sources,collect=collect,render=render,RAW_ATTEMPTS=RAW_ATTEMPTS))(out,append)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=('prepare','status','finalize','watch'))
    p.add_argument('--base',type=Path,default=BASE);p.add_argument('--out',type=Path);p.add_argument('--append',action='store_true');p.add_argument('--poll-seconds',type=float,default=30)
    a=p.parse_args(argv);out=(a.out or a.base/'runs/scientific_results_v2').resolve();indexer.require(0<a.poll_seconds<=30,'Poll at most30seconds')
    if a.mode=='prepare':prepare(a.base,out);print('PREPARED');return 0
    with (out/'compose.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            try:result=gate(out)[2] if a.mode=='status' else finalize(out,a.append)
            except Exception as exc:
                indexer.atomic(out/'ERROR.json',dict(schema=SCHEMA+'_error',status='FAIL',type=type(exc).__name__,message=str(exc),at=indexer.now()));raise
            print(__import__('json').dumps({k:result[k] for k in ('status','scientific_status','waiting_for','needs_recovery') if k in result}),flush=True)
            if a.mode!='watch' or result['status']!='WAITING':return 1 if result['status']=='NEEDS_RECOVERY' else 0
            time.sleep(a.poll_seconds)


if __name__=='__main__':raise SystemExit(main())
