"""Copy the fixed matched source cohort into four equally sized native shards.

Selection is already sealed using inputs only. Token sequences are copied from
the full, independently verified206165-row compiler; every copied ID hash is
checked again. No tokenization, GT, truncation or new sampling occurs here.
"""
from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path
from compile_native_source_test import (BASE,TOKENIZER,SCHEMA,atomic,read,sha,jhash,require,now,
                                       install_readonly_guard,verify_files)
from select_source_test_main_cohort import hash_value


def derive(compiled,selection,out, *, workers=4,production=True):
    compiled,selection,out=(Path(p).resolve() for p in (compiled,selection,out))
    require(workers==4 or not production,'Production matched cohort uses exactly4 equal native shards')
    guard=install_readonly_guard(selection/'inputs.jsonl',selection/'READY.json',TOKENIZER,out,
                                  additional_read_roots=(compiled,selection))
    import numpy as np
    source=read(compiled/'READY.json');seal=read(compiled/'COMPLETE.json');chosen=read(selection/'READY.json')
    require(source['status']=='PASS' and seal['ready_sha256']==sha(compiled/'READY.json'),'Full native source not sealed')
    require(chosen['source_input_sha256']==source['source_input_sha256'],'Selection and compiled full source inputs differ')
    require(sha(selection/'selected_uids.jsonl')==chosen['selection']['sha256'],'Fixed selection changed')
    selection_seal=read(selection/'INPUTS_COMPLETE.json')
    for name,s in selection_seal['files_sha256'].items():require(sha(selection/name)==s,'Changed sealed inference selection')
    if production:require(chosen['rows']==30000 and source['n_questions']==206165,'Production matched/full denominators differ')
    require(chosen['rows']%workers==0,'Matched cohort must divide equally into native shards')
    out.mkdir(parents=True,exist_ok=True)
    config={'schema':SCHEMA+'_matched_config','source_full_native_root':str(compiled),
        'mode':'matched_main30000_noGT_selection',
        'source_full_native_ready_sha256':sha(compiled/'READY.json'),'source_full_native_complete_sha256':sha(compiled/'COMPLETE.json'),
        'source_input_sha256':source['source_input_sha256'],'source_rows':source['n_questions'],
        'selection_root':str(selection),'selection_ready_sha256':sha(selection/'READY.json'),
        'selection_uids_sha256':sha(selection/'selected_uids.jsonl'),'selected_rows':chosen['rows'],'workers':workers,
        'native_cache_order':'ascending (sha256(str(20261022)+NUL+UID), UID); same fixed selected UID set',
        'source_row_index_mapping':'source_row_index retains original206165 coordinate; native_cache_global_index is independent0..29999 position',
        'deriver_source_sha256':sha(__file__),'compiler_source_sha256':sha(Path(__file__).with_name('compile_native_source_test.py')),
        'labels_read':False,'isolation':guard}
    cp=out/'config.json'
    if cp.exists():require(read(cp)==config,'Existing matched native output uses another recipe')
    else:atomic(cp,config)
    if (out/'COMPLETE.json').exists():
        marker=read(out/'COMPLETE.json');require(marker['config_sha256']==sha(cp),'Changed matched native config')
        manifest=read(out/'READY.json');require(marker['ready_sha256']==sha(out/'READY.json'),'Changed matched native READY')
        for s in manifest['shards']:
            require(sha(out/s['ready_file'])==s['ready_sha256'],'Changed matched shard READY')
            verify_files(out/s['directory'],read(out/s['ready_file']))
        return manifest
    selected={}
    with (selection/'selected_uids.jsonl').open() as f:
        for raw in f:
            x=json.loads(raw);require(x['row_uid'] not in selected,'Duplicate preselected UID')
            require(x['selection_hash']==hash_value(x['row_uid']),'Changed deterministic selection hash');selected[x['row_uid']]=x
    require(len(selected)==chosen['rows'],'Selection UID denominator differs')
    source_arrays={};selected_rows={};source_next=0
    for s in source['shards']:
        d=compiled/s['directory'];r=read(d/'READY.json')
        require(sha(d/'READY.json')==s['ready_sha256'],'Changed full source shard READY');verify_files(d,r)
        source_arrays[s['directory']]={'tokens':np.memmap(d/'tokens.bin',mode='r',dtype='<u4'),
            'offsets':np.load(d/'token_offsets.npy',mmap_mode='r',allow_pickle=False)}
        with (d/'uids.jsonl').open() as f:
            for local,raw in enumerate(f):
                x=json.loads(raw);require(x['source_row_index']==source_next,'Full source global coordinate not contiguous');source_next+=1
                if x['row_uid'] not in selected:continue
                q=selected[x['row_uid']]
                require(q['source_row_index']==x['source_row_index'] and q['input_row_sha256']==x['input_row_sha256']
                    and q['native_input_ids_sha256']==x['native_input_ids_sha256'],'Selected UID/native mapping changed')
                require(x['row_uid'] not in selected_rows,'Repeated selected source UID');selected_rows[x['row_uid']]=(s['directory'],local,x)
    require(source_next==source['n_questions'] and set(selected_rows)==set(selected),'Full source/matched UID coverage differs')
    order=sorted(selected,key=lambda uid:(hash_value(uid),uid));per=len(order)//workers;shards=[];domains=Counter();tasks=Counter()
    for shard in range(workers):
        d=out/f'shard{shard}';require(not d.exists(),'Unsealed matched shard exists; retain for diagnosis/use a new output')
        d.mkdir();start=shard*per;end=(shard+1)*per;offsets=[0];lengths=[];slots=[];nopts=[];uid_offsets=[0];scounts=Counter();tcounts=Counter()
        with (d/'tokens.bin').open('wb') as tf,(d/'uids.jsonl').open('wb') as uf:
            for native_index in range(start,end):
                uid=order[native_index];source_dir,local,record=selected_rows[uid];arr=source_arrays[source_dir]
                b,e=map(int,arr['offsets'][local:local+2]);ids=arr['tokens'][b:e]
                require(jhash(ids.tolist())==record['native_input_ids_sha256'],'Copied native sequence differs from original row hash')
                tf.write(ids.tobytes());n=len(ids);offsets.append(offsets[-1]+n);lengths.append(n);slots.append(n-1);nopts.append(record['n_options'])
                x={**record,'native_cache_global_index':native_index}
                payload=(json.dumps(x,ensure_ascii=False,separators=(',',':'))+'\n').encode();uf.write(payload);uid_offsets.append(uid_offsets[-1]+len(payload))
                scounts[x['domain']]+=1;tcounts[x['domain']+'/'+x['task']]+=1
        files={}
        for name,values,dtype in [('token_offsets',offsets,'<u8'),('lengths',lengths,'<u4'),('slots',slots,'<u4'),('nopts',nopts,'<u2'),('uid_offsets',uid_offsets,'<u8')]:
            p=d/(name+'.npy');a=np.asarray(values,dtype=dtype);np.save(p,a,allow_pickle=False)
            files[name]={'file':p.name,'path':str(p),'sha256':sha(p),'bytes':p.stat().st_size,'dtype':dtype,'shape':list(a.shape),'rows':len(values)}
        for name,fn,dtype,shape in [('tokens','tokens.bin','<u4',[offsets[-1]]),('uids','uids.jsonl','jsonl',[per])]:
            p=d/fn;files[name]={'file':fn,'path':str(p),'sha256':sha(p),'bytes':p.stat().st_size,'dtype':dtype,'shape':shape,'rows':shape[0]}
        r={'schema':SCHEMA+'_shard','status':'PASS','shard':shard,'n_questions':per,'global_start':start,'global_end_exclusive':end,
            'production_result_eligible':True,
            'global_index_rule':'native_cache_global_index contiguous [start,end); source_row_index remains original noncontiguous full-test index',
            'domains':dict(scounts),'tasks':dict(tcounts),'files':files,'all_native_id_hashes_equal':True,
            'labels_read':False,'config':config,'at':now()}
        atomic(d/'READY.json',r);atomic(d/'COMPLETE.json',{'schema':SCHEMA+'_shard_seal','status':'PASS',
            'ready_sha256':sha(d/'READY.json'),'files_sha256':{v['file']:v['sha256'] for v in files.values()}})
        shards.append({'directory':d.name,'n_questions':per,'global_start':start,'global_end_exclusive':end,
            'ready_file':str((d/'READY.json').relative_to(out)),'ready_sha256':sha(d/'READY.json'),
            'complete_file':str((d/'COMPLETE.json').relative_to(out)),'complete_sha256':sha(d/'COMPLETE.json')})
        domains.update(scounts);tasks.update(tcounts)
    manifest={'schema':SCHEMA,'status':'PASS','n_questions':len(order),'source_rows':source['n_questions'],
        'production_result_eligible':True,'mode':config['mode'],
        'domains':dict(domains),'tasks':dict(tasks),'config':config,'config_sha256':sha(cp),
        'source_input_sha256':source['source_input_sha256'],'selected_input_sha256':chosen['inputs']['sha256'],
        'selection_uids_sha256':chosen['selection']['sha256'],'tokenizer_sha256':source['tokenizer_sha256'],
        'source_row_index_mapping':config['source_row_index_mapping'],'native_cache_order':config['native_cache_order'],
        'shards':shards,'all_native_id_hashes_equal':True,'labels_read':False,'guard_forbidden_paths':source['guard_forbidden_paths'],
        'scope':'fixed matched30000 source cohort; not full206165 test','at':now()}
    atomic(out/'READY.json',manifest);atomic(out/'COMPLETE.json',{'schema':SCHEMA+'_seal','status':'PASS','n_questions':len(order),
        'config_sha256':sha(cp),'ready_sha256':sha(out/'READY.json'),'files_sha256':{'config.json':sha(cp),'READY.json':sha(out/'READY.json'),
            **{s['complete_file']:s['complete_sha256'] for s in shards},**{s['ready_file']:s['ready_sha256'] for s in shards}}})
    return manifest


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--compiled',type=Path,default=BASE/'runs/native_source_test')
    p.add_argument('--selection',type=Path,default=BASE/'runs/data/source_test_main30000')
    p.add_argument('--out',type=Path,default=BASE/'runs/native_source_test_main30000');a=p.parse_args()
    r=derive(a.compiled,a.selection,a.out);print(json.dumps({'status':r['status'],'n_questions':r['n_questions'],'out':str(a.out)}))


if __name__=='__main__':main()
