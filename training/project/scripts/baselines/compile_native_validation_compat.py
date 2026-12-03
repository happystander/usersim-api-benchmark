"""Fixed first3 validation rows, with the original explicit uint32-LE hash schema.

The older selected train/validation export records stage3_data.input_sha256:
SHA256 of uint32-LE bytes. New source_test exports use compact JSON ID hashes.
These are separate contracts; this compiler never tries alternative schemas or
changes the original metadata hash. This tiny cache is not a test result.
"""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from compile_native_source_test import (BASE,ROOT,TOKENIZER,SCHEMA,atomic,read,sha,jhash,require,
    now,install_readonly_guard,visible_state,suffix_text,verify_files)


def build(inputs,tokenizer,out):
    inputs,tokenizer,out=(Path(p).resolve() for p in (inputs,tokenizer,out));ready=inputs.parent/'READY.json'
    require(inputs.name=='inputs.jsonl' and inputs.parent.name=='validation',
            'Explicit u4le compatibility compiler only accepts the validation export')
    guard=install_readonly_guard(inputs,ready,tokenizer,out)
    import numpy as np
    from tokenizers import Tokenizer
    spec=read(ready);require(Path(spec['inputs']['path']).resolve()==inputs and spec['inputs']['sha256']==sha(inputs),
                             'Validation input seal changed')
    hash_source=ROOT/'src/decider_usersim/stage3_data.py'
    require('np.asarray(ids, dtype="<u4").tobytes()' in hash_source.read_text(),
            'Original validation byte-hash contract changed')
    config={'schema':SCHEMA+'_validation_u4le_compat_v1','mode':'validation_first3_compatibility_u4le_v1',
        'inputs':str(inputs),'input_sha256':spec['inputs']['sha256'],'input_ready_sha256':sha(ready),
        'tokenizer':str(tokenizer),'tokenizer_sha256':sha(tokenizer),'compiler_sha256':sha(__file__),
        'shared_renderer_sha256':sha(Path(__file__).with_name('compile_native_source_test.py')),
        'native_input_ids_hash_schema':'sha256_u4le','original_hash_source':str(hash_source),
        'original_hash_source_sha256':sha(hash_source),'original_hash_function':'input_sha256',
        'selection':'first3 rows in original validation inputs order; no test/GT/score reads',
        'production_result_eligible':False,'labels_read':False,'isolation':guard}
    out.mkdir(parents=True,exist_ok=True);cp=out/'config.json'
    if cp.exists():require(read(cp)==config,'Compatibility config changed')
    else:atomic(cp,config)
    if (out/'COMPLETE.json').exists():
        m=read(out/'READY.json');require(read(out/'COMPLETE.json')['ready_sha256']==sha(out/'READY.json'),'Compatibility seal changed')
        verify_files(out/'shard0',read(out/'shard0/READY.json'));return m
    shard=out/'shard0';require(not shard.exists(),'Unsealed compatibility output retained; use a new output')
    shard.mkdir();t=Tokenizer.from_file(str(tokenizer));offsets=[0];lengths=[];nopts=[];uid_offsets=[0];domains=Counter();tasks=Counter()
    try:
        with inputs.open() as source,(shard/'tokens.bin').open('wb') as tf,(shard/'uids.jsonl').open('wb') as uf:
            for index in range(3):
                raw=next(source);r=json.loads(raw)
                ids=t.encode('Context:\n'+visible_state(r),add_special_tokens=False).ids+t.encode(suffix_text(r),add_special_tokens=False).ids
                payload=np.asarray(ids,dtype='<u4').tobytes();actual=hashlib.sha256(payload).hexdigest()
                expected=r['metadata_sanitized']['native_input_ids_sha256']
                require(actual==expected,'Explicit original u4le validation token hash mismatch: '+r['row_uid'])
                tf.write(payload);offsets.append(offsets[-1]+len(ids));lengths.append(len(ids));nopts.append(len(r['options']))
                info={k:r[k] for k in ('row_uid','id','domain','dataset','task','user_id','options','option_values','ordered','metadata_sanitized')}
                info.update(source_row_index=index,native_cache_global_index=index,n_options=len(r['options']),n_tokens=len(ids),
                    native_input_ids_sha256=expected,native_input_ids_hash_schema='sha256_u4le',
                    compiled_native_json_ids_sha256=jhash(ids),input_row_sha256=jhash(r),
                    source_raw_line_sha256=hashlib.sha256(raw.encode()).hexdigest())
                data=(json.dumps(info,ensure_ascii=False,separators=(',',':'))+'\n').encode();uf.write(data);uid_offsets.append(uid_offsets[-1]+len(data))
                domains[r['domain']]+=1;tasks[r['domain']+'/'+r['task']]+=1
    except Exception as exc:
        atomic(out/'FAILURE.json',{'status':'FAIL','error':str(exc),'hash_schema':'sha256_u4le',
            'row':r if 'r' in locals() else None,'labels_read':False,'no_alternative_hashes_tried':True});raise
    files={}
    for name,values,dtype in [('token_offsets',offsets,'<u8'),('lengths',lengths,'<u4'),('slots',[x-1 for x in lengths],'<u4'),
                               ('nopts',nopts,'<u2'),('uid_offsets',uid_offsets,'<u8')]:
        p=shard/(name+'.npy');a=np.asarray(values,dtype=dtype);np.save(p,a,allow_pickle=False)
        files[name]={'file':p.name,'path':str(p),'sha256':sha(p),'bytes':p.stat().st_size,'dtype':dtype,'shape':list(a.shape),'rows':len(values)}
    for name,filename,dtype,n in [('tokens','tokens.bin','<u4',offsets[-1]),('uids','uids.jsonl','jsonl',3)]:
        p=shard/filename;files[name]={'file':filename,'path':str(p),'sha256':sha(p),'bytes':p.stat().st_size,'dtype':dtype,'shape':[n],'rows':n}
    sr={'schema':SCHEMA+'_shard','status':'PASS','shard':0,'n_questions':3,'global_start':0,'global_end_exclusive':3,
        'native_input_ids_hash_schema':'sha256_u4le','config':config,'production_result_eligible':False,
        'files':files,'all_native_id_hashes_equal':True,'domains':dict(domains),'tasks':dict(tasks),'labels_read':False}
    atomic(shard/'READY.json',sr);atomic(shard/'COMPLETE.json',{'schema':SCHEMA+'_shard_seal','status':'PASS',
        'ready_sha256':sha(shard/'READY.json'),'files_sha256':{x['file']:x['sha256'] for x in files.values()}})
    manifest={'schema':SCHEMA,'status':'PASS','mode':config['mode'],'n_questions':3,'source_rows':spec['rows'],
        'production_result_eligible':False,'native_input_ids_hash_schema':'sha256_u4le','config':config,'config_sha256':sha(cp),
        'source_input_sha256':spec['inputs']['sha256'],'tokenizer_sha256':config['tokenizer_sha256'],
        'source_row_index_mapping':'first3 original validation rows; not source test',
        'domains':dict(domains),'tasks':dict(tasks),'all_native_id_hashes_equal':True,'labels_read':False,
        'guard_forbidden_paths':[str(inputs.parent/'labels.jsonl'),str(BASE/'runs/data/source_test')],
        'shards':[{'directory':'shard0','global_start':0,'global_end_exclusive':3,'n_questions':3,
            'ready_file':'shard0/READY.json','ready_sha256':sha(shard/'READY.json'),
            'complete_file':'shard0/COMPLETE.json','complete_sha256':sha(shard/'COMPLETE.json')}],'at':now()}
    atomic(out/'READY.json',manifest);atomic(out/'COMPLETE.json',{'schema':SCHEMA+'_seal','status':'PASS','n_questions':3,
        'config_sha256':sha(cp),'ready_sha256':sha(out/'READY.json'),
        'files_sha256':{p:sha(out/p) for p in ('config.json','READY.json','shard0/READY.json','shard0/COMPLETE.json')}})
    return manifest


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--inputs',type=Path,default=BASE/'runs/data/validation/inputs.jsonl')
    p.add_argument('--tokenizer',type=Path,default=TOKENIZER);p.add_argument('--out',type=Path,default=BASE/'runs/native_validation_compat3_u4le')
    a=p.parse_args();r=build(a.inputs,a.tokenizer,a.out);print(json.dumps({'status':r['status'],'n_questions':r['n_questions'],'out':str(a.out)}))


if __name__=='__main__':main()
