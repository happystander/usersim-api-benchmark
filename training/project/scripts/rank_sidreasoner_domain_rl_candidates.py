#!/usr/bin/env python3
"""Portable GT-blind SID pools from the sealed validation-selected TIGER weights."""
from __future__ import annotations
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import torch
from decider_usersim import sidreasoner_tiger as t
import train_tiger_sidreasoner as training
from rank_tiger_sidreasoner import validate_prediction, restore_journal

SOURCES=(*training.SOURCES,'scripts/rank_sidreasoner_domain_rl_candidates.py')
STOP=False


def content_identity(identity):
    return {key:value for key,value in identity.items() if key!='path'}


def prepare(args):
    directory=Path(args.data).resolve()
    manifest,cat,identity=t.load_data(directory,('queries_'+args.split+'.jsonl',))
    queries=list(t.json_rows(directory/('queries_'+args.split+'.jsonl')))
    for query in queries:t.validate_row(query,cat,labeled=False)
    t.require(len(queries)==manifest['counts'][args.split]
        and len({q['sample_id'] for q in queries})==len(queries),'Every unchanged author row must be ranked')
    checkpoint=t.checkpoint_identity(args.checkpoint);config=checkpoint['config']
    finished=t.read(args.tiger_finished)
    t.require(config.get('schema')=='sidreasoner_tiger_training_v1'
        and config.get('smoke') is args.smoke
        and content_identity(config['data_identity'])==content_identity(identity)
        and config['source_sha256']==training.sources(), 'Moved TIGER/data bytes or original runtime changed')
    t.require(t.digest(args.tiger_finished)==args.expected_finished_sha256
        and finished.get('status')=='PASS' and finished.get('test_used_for_selection') is False
        and finished['selection_metric']=='validation_sid_ndcg_at_10'
        and finished['best_checkpoint_complete_sha256']==checkpoint['complete_sha256']
        and Path(finished['best_checkpoint']).name==Path(checkpoint['path']).name
        and content_identity(finished['data_identity'])==content_identity(identity)
        and finished['best_validation']==checkpoint['progress']['best_validation'],
        'Only the exact original validation-selected checkpoint may be relocated')
    source_hashes={name:t.digest(ROOT/name) for name in SOURCES}
    run={'schema':'sidreasoner_tiger_rank_config_v1','domain':manifest['domain'],'split':args.split,
        'data_identity':config['data_identity'],'relocated_data_identity':identity,'checkpoint':checkpoint,
        'source_tiger_finished_sha256':args.expected_finished_sha256,'n_questions':len(queries),
        'queries_sha256':t.digest(directory/('queries_'+args.split+'.jsonl')),'k':10,'beam_size':10,
        'length_penalty':0.,'full_catalog':True,'seen_filter':False,'gt_injection':False,
        'metric_supervision_not_read':True,'source_sha256':config['source_sha256'],
        'portable_source_sha256':source_hashes,'cpu':args.cpu,'device':args.device,
        'batch_size':args.batch_size,'cpu_threads':args.cpu_threads,'smoke':args.smoke}
    return queries,cat,checkpoint,run


def rank(args):
    out=Path(args.out).resolve();out.mkdir(parents=True,exist_ok=True)
    with (out/'ranking.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        queries,cat,checkpoint,config=prepare(args)
        t.require(not out.is_relative_to(Path(args.data).resolve())
            and not out.is_relative_to(Path(args.checkpoint).resolve()),'Output overlaps immutable data/model')
        if (out/'run_config.json').exists():t.require(t.read(out/'run_config.json')==config,'Ranking resume recipe changed')
        else:t.atomic(out/'run_config.json',config)
        if (out/'COMPLETE').exists():
            marker=t.read(out/'COMPLETE');t.require(marker['status']=='PASS','Invalid completion')
            for name,sha in marker['files_sha256'].items():t.require(t.digest(out/name)==sha,'Rank artifact changed')
            return
        if args.prepare_only:
            print(json.dumps({'status':'PASS','n_questions':len(queries),'gpu_started':False}));return
        if args.cpu:
            torch.set_num_threads(args.cpu_threads);device=torch.device('cpu')
        else:
            t.require(args.device>=0 and os.environ.get('CUDA_VISIBLE_DEVICES')==str(args.device),'Wrong reserved physical GPU')
            torch.cuda.set_device(0);device=torch.device('cuda',0)
        model=t.TIGER(t.ModelConfig(**checkpoint['config']['model'])).to(device)
        model.load_state_dict(torch.load(Path(args.checkpoint)/'model.pt',map_location='cpu',weights_only=True),strict=True)
        model.eval();path=out/'predictions.jsonl'
        t.require(args.resume or not path.exists(),'Existing inference journal requires resume')
        count=restore_journal(path,queries,cat,checkpoint,10,repair=args.resume)
        if (out/'STOPPED.json').exists():
            t.require(args.resume,'Stopped ranking requires resume')
            (out/'STOPPED.json').rename(out/f'STOPPED.previous.{time.time_ns()}.json')
        with path.open('ab') as stream:
            for start in range(count,len(queries),args.batch_size):
                if STOP:
                    t.atomic(out/'STOPPED.json',{'status':'STOPPED','completed':start});return
                batch=queries[start:start+args.batch_size]
                predictions=t.predict(model,batch,cat,beam_size=10,k=10)
                for offset,(query,prediction) in enumerate(zip(batch,predictions)):
                    record={**query,**prediction,'index':start+offset,
                        'checkpoint_sha256':checkpoint['files_sha256']['model.pt']}
                    validate_prediction(record,query,cat,checkpoint,10)
                    stream.write(json.dumps(record,ensure_ascii=False,allow_nan=False).encode()+b'\n')
                stream.flush();os.fsync(stream.fileno())
                progress={'event':'ranking_progress','domain':config['domain'],'split':args.split,
                    'completed':min(start+args.batch_size,len(queries)),'n_questions':len(queries)}
                t.atomic(out/'status.json',progress);print(json.dumps(progress),flush=True)
        t.require(restore_journal(path,queries,cat,checkpoint,10)==len(queries),'Incomplete official query coverage')
        for name,sha in config['portable_source_sha256'].items():t.require(t.digest(ROOT/name)==sha,'Frozen ranking source changed')
        t.atomic(out/'ranking_manifest.json',{**config,'schema':'sidreasoner_tiger_rank_v1','status':'PASS',
            'predictions_sha256':t.digest(path),'collision_policy':'Original author SID groups with every item alias, lexical item-ID order'})
        t.atomic(out/'COMPLETE',{'status':'PASS','n_questions':len(queries),
            'files_sha256':{name:t.digest(out/name) for name in ('run_config.json','ranking_manifest.json','predictions.jsonl')}})


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('data','checkpoint','tiger-finished','expected-finished-sha256','out'):parser.add_argument('--'+name,required=True)
    parser.add_argument('--split',choices=('train','validation'),required=True)
    parser.add_argument('--device',type=int,default=0);parser.add_argument('--batch-size',type=int,default=128)
    parser.add_argument('--cpu-threads',type=int,default=4)
    for name in ('cpu','smoke','resume','prepare-only'):parser.add_argument('--'+name,action='store_true')
    args=parser.parse_args(argv)
    t.require(args.batch_size>0 and args.cpu_threads>0,'Invalid portable beam batch/thread budget')
    def stop(*_):
        global STOP
        STOP=True
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop);rank(args)


if __name__=='__main__':main()
