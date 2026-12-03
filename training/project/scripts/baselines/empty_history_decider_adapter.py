#!/usr/bin/env python3
"""Two fixed policies on newly compiled empty-visible-history inputs only.

The frozen native V3 loader, exact-file GT guard, collate, forward, T1 and
journal are reused in a private module namespace. No old module is mutated.
"""
from __future__ import annotations
import argparse
import importlib.util
from pathlib import Path
import empty_history_common as c
from compile_empty_history_usersim import verify_cache

PARENT=c.ROOT/'scripts/baselines/native_decider_adapter_v3.py'
PARENT_SHA='ba2a56ae1478f2f27287ccf1524d59fcfd1fc15dedfd5571b75cad6ff084ce09'


def engine():
 c.require(c.sha(PARENT)==PARENT_SHA,'Frozen native V3 source changed')
 spec=importlib.util.spec_from_file_location('_empty_history_native_private',PARENT)
 module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
 module.SCHEMA=c.RUN_SCHEMA;module.RECORD_SCHEMA=c.RECORD_SCHEMA
 module.source_identity=c.sources
 old_record=module.logits_to_record
 def record(meta,logits,config_sha,model):
  result=old_record(meta,logits,config_sha,model)
  result['context_audit']['history_policy']='empty_visible_history; unchanged target/question/options; no truncation'
  result['context_audit']['visible_history_count']=0
  result['exposure_audit']['selection']='fixed SFT4375/jointRL4, empty-history ablation; no result selection'
  result['record_sha256']=module.digest({k:v for k,v in result.items() if k!='record_sha256'})
  return result
 module.logits_to_record=record
 Original=module.CompiledShard
 class EmptyShard(Original):
  def __init__(self,root,index):
   condition,ready=verify_cache(root,production=False)
   super().__init__(root,index)
   c.require(self.root_ready['schema']==c.CACHE_SCHEMA,'Wrong input condition')
   c.require(all(m['metadata_sanitized']['visible_history_count']==0 and
    set(m['metadata_sanitized'])=={'native_index','visible_context_sha256','visible_history_count','native_input_ids_sha256'}
    for m in self.metas),'History-derived audit data leaked into model input')
   c.require(all(int(x)<=c.MAX_LENGTH for x in self.arrays['lengths']),'Native cap8192 exceeded')
   self.identity['ablation_condition_seal_sha256']=c.sha(Path(root)/'ABLATION_COMPLETE.json')
   self.identity['history_condition']='empty_visible_history'
 module.CompiledShard=EmptyShard
 return module


def infer(args):
 c.fixed_model(args.policy)
 c.require(Path(args.reference_root).resolve()==(c.BASE/'runs/reference_models').resolve(),'Only frozen model reference registry is allowed')
 verify_cache(args.compiled,production=not args.allow_smoke)
 return engine().infer(args)


def main(argv=None):
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--compiled',type=Path,default=c.COMPILED);p.add_argument('--shard-index',type=int,required=True)
 p.add_argument('--policy',choices=c.POLICIES,required=True);p.add_argument('--out',type=Path,required=True)
 p.add_argument('--reference-root',type=Path,default=c.BASE/'runs/reference_models')
 p.add_argument('--model-lock',type=Path,default=c.ROOT/'configs/decider_model_lock.json')
 p.add_argument('--batch-rows',type=int,default=2);p.add_argument('--batch-tokens',type=int,default=16384)
 p.add_argument('--device',default='cuda:0');p.add_argument('--resume',action='store_true')
 p.add_argument('--allow-smoke',action='store_true');p.add_argument('--forbidden-path',action='append',default=[])
 a=p.parse_args(argv)
 c.require(a.shard_index>=0 and a.batch_rows==2 and a.batch_tokens==16384,'Fixed native batch budget is2/16384')
 infer(a)


if __name__=='__main__':main()
