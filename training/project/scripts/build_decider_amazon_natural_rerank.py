#!/usr/bin/env python3
"""Seal natural SASRec pools into GT-free Decider native input and separate labels."""
from __future__ import annotations
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'vendor/decider')]
from decider_usersim.amazon_natural_rerank import (
    SCHEMA, FILES, NaturalRerankDataset, canonical, digest, pack_query, project_history, require,
)
SOURCES=('scripts/build_decider_amazon_natural_rerank.py','src/decider_usersim/amazon_natural_rerank.py',
         'vendor/decider/decider/prompt.py')


def read_rows(path):
    with Path(path).open() as handle:
        for line in handle:
            require(bool(line.strip()), 'Blank input record')
            yield json.loads(line)


def atomic(path,value):
    path=Path(path); temporary=path.with_name(path.name+'.tmp')
    temporary.write_bytes(canonical(value)+b'\n'); temporary.replace(path)


class CachedTokenizer:
    def __init__(self,tokenizer): self.tokenizer,self.cache=tokenizer,{}
    def encode(self,text,**kwargs):
        if text not in self.cache:self.cache[text]=self.tokenizer.encode(text,**kwargs)
        return self.cache[text]


def write_cache(raw_rows, rankings, metadata_lookup, tokenizer, out, labels_out, *, requested_k=10,
                split='test', seed=20261013, expected_rows=5000, evidence=None, tokenizer_pins=None):
    """Inputs share IDs exactly. Labels are physically outside the inference cache."""
    out,labels_out=Path(out).resolve(),Path(labels_out).resolve()
    require(out!=labels_out and not labels_out.is_relative_to(out) and not out.is_relative_to(labels_out), 'Supervision must be outside inference cache')
    require(not out.exists() and not labels_out.exists(), 'Refuse overwriting an existing cache/labels directory')
    require(split in ('validation','test'), 'Only independently held-out splits are allowed')
    raw=list(raw_rows); rank=list(rankings)
    require(len({r['sample_id'] for r in raw})==len(raw) and len({r['sample_id'] for r in rank})==len(rank), 'Duplicate raw or ranking query')
    require({r['sample_id'] for r in raw}=={r['sample_id'] for r in rank}, 'Every query, including cold/absent GT, needs its unchanged pool')
    require(expected_rows is None or len(raw)==expected_rows, 'Primary heldout count differs')
    rankmap={row['sample_id']:row for row in rank}
    out.mkdir(parents=True); labels_out.mkdir(parents=True)
    names={'tokens':'tokens.bin','records':'records.jsonl',**{key:key+'.npy' for key in ('token_offsets','lengths','slots','nopts')}}
    arrays={'token_offsets':[0],'lengths':[],'slots':[],'nopts':[]}; labels=[]; stats=defaultdict(lambda:{'n_questions':0,'short_pool_count':0,'empty_pool_count':0})
    tok=CachedTokenizer(tokenizer)
    with (out/names['tokens']).open('wb') as tokens,(out/names['records']).open('wb') as records:
        for index,row in enumerate(raw):
            require(row.get('split',split)==split, 'Query belongs to a different heldout split')
            target_time=row['target_timestamp']; times=row['history_timestamps']
            require(type(target_time) is int and all(t<target_time for t in times), 'History contains simultaneous/future target interaction')
            query=project_history(row); ranked=rankmap[row['sample_id']]
            needed=set(query['history_item_ids'])|set(ranked['candidate_item_ids'])
            metadata=metadata_lookup(row['domain'],needed)
            native,record=pack_query(query,ranked,metadata,tok,requested_k=requested_k,seed=seed)
            record.update(index=index,split=split)
            records.write(canonical(record)+b'\n'); tokens.write(np.asarray(native['ids'],dtype='<u4').tobytes())
            arrays['token_offsets'].append(arrays['token_offsets'][-1]+len(native['ids']))
            arrays['lengths'].append(len(native['ids'])); arrays['slots'].append(native['slots'][0] if native['slots'] else -1)
            arrays['nopts'].append(record['n_options'])
            labels.append({'sample_id':row['sample_id'],'domain':row['domain'],'user_id':row['user_id'],'split':split,
                           'target_item_id':row['target_item_id'],'target_source_id':row['target_source_id'],'target_timestamp':target_time})
            group=stats[row['domain']];group['n_questions']+=1;group['short_pool_count']+=record['n_options']<requested_k;group['empty_pool_count']+=record['n_options']==0
    dtypes={'token_offsets':'<u8','lengths':'<u4','slots':'<i4','nopts':'<u2'}
    for key,values in arrays.items():np.save(out/names[key],np.asarray(values,dtype=dtypes[key]),allow_pickle=False)
    manifest={'schema':SCHEMA,'split':split,'n_questions':len(raw),'max_length':10000,'requested_k':requested_k,
              'layout':'plain state_first','temperature':1.0,'permutation_seed':seed,
              'candidate_policy':'unchanged complete natural SASRec pool; no target injection; original rank/score never rendered',
              'supervision_policy':'inference cache contains no supervision; metric labels live in a separate directory',
              'probability_policy':'one query and entire pool in a single joint restricted softmax; never compare grouped softmax probabilities',
              'context_policy':'maximal contiguous recent suffix of complete past interactions; same frozen tokens for all policies',
              'outside_training_option_counts':requested_k>10,'domains':dict(stats),
              'source_evidence_sha256':evidence or {},'tokenizer_files_sha256':tokenizer_pins or {},
              'files':{key:{'file':name,'bytes':(out/name).stat().st_size,'sha256':digest(out/name)} for key,name in names.items()}}
    atomic(out/'manifest.json',manifest)
    # Seal only after all six native files and every independent label are written.
    atomic(out/'COMPLETE',{'status':'PASS','manifest_sha256':digest(out/'manifest.json')})
    dataset=NaturalRerankDataset(out)
    with (labels_out/'labels.jsonl').open('wb') as handle:
        for row in labels:handle.write(canonical(row)+b'\n')
    label_manifest={'schema':'amazon_natural_rerank_metric_labels_v1','split':split,'n_questions':len(labels),
                    'native_manifest_sha256':digest(out/'manifest.json'),'labels_file':'labels.jsonl',
                    'labels_sha256':digest(labels_out/'labels.jsonl'),'source_evidence_sha256':evidence or {}}
    atomic(labels_out/'manifest.json',label_manifest);atomic(labels_out/'COMPLETE',{'status':'PASS','manifest_sha256':digest(labels_out/'manifest.json')})
    return manifest,label_manifest


def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw-history',nargs='+',required=True);p.add_argument('--rankings',nargs='+',required=True)
    p.add_argument('--metadata-db',required=True);p.add_argument('--model',required=True)
    p.add_argument('--out',required=True);p.add_argument('--labels-out',required=True)
    p.add_argument('--split',choices=('validation','test'),required=True);p.add_argument('--k',type=int,default=10)
    p.add_argument('--seed',type=int,default=20261013);p.add_argument('--expected-rows',type=int,default=5000)
    return p.parse_args(argv)


def main(argv=None):
    from transformers import AutoTokenizer
    args=parse_args(argv);evidence={str(Path(path).resolve()):digest(path) for path in (*args.raw_history,*args.rankings,args.metadata_db)}
    for name in SOURCES:evidence[str(ROOT/name)]=digest(ROOT/name)
    for path in args.rankings:
        parent=Path(path).resolve().parent
        for name in ('ranking_manifest.json','COMPLETE'):
            require((parent/name).is_file(), 'Ranking must have immutable model/query/source seals')
            evidence[str(parent/name)]=digest(parent/name)
        marker=json.loads((parent/'COMPLETE').read_text());manifest=json.loads((parent/'ranking_manifest.json').read_text())
        require(marker.get('status')=='PASS' and manifest.get('schema')=='amazon_sasrec_v2_rank_v1'
                and manifest.get('status')=='PASS' and manifest.get('k')==args.k
                and marker.get('ranking_manifest_sha256')==digest(parent/'ranking_manifest.json')
                and marker.get('files_sha256')=={'ranking_manifest.json':digest(parent/'ranking_manifest.json'),
                                               'predictions.jsonl':digest(path)}
                and manifest.get('predictions_sha256')==digest(path), 'Ranking predictions/model/query seal differs')
    database=sqlite3.connect('file:'+str(Path(args.metadata_db).resolve())+'?mode=ro',uri=True)
    metadata_cache={}
    def lookup(domain,items):
        missing=[item for item in items if (domain,item) not in metadata_cache]
        for item in missing:
            row=database.execute('SELECT payload FROM metadata WHERE domain=? AND item_id=?',(domain,item)).fetchone()
            metadata_cache[(domain,item)]=json.loads(row[0]) if row else {}
        return {item:metadata_cache[(domain,item)] for item in items}
    model=Path(args.model).resolve();pins={name:digest(model/name) for name in ('tokenizer.json','tokenizer_config.json')}
    raw=(row for path in args.raw_history for row in read_rows(path));rank=(row for path in args.rankings for row in read_rows(path))
    native,labels=write_cache(raw,rank,lookup,AutoTokenizer.from_pretrained(model,local_files_only=True),args.out,args.labels_out,
                            requested_k=args.k,split=args.split,seed=args.seed,expected_rows=args.expected_rows,evidence=evidence,tokenizer_pins=pins)
    print(json.dumps({'status':'PASS','native':str(Path(args.out).resolve()),'labels':str(Path(args.labels_out).resolve()),'n_questions':native['n_questions']}))


if __name__=='__main__':main()
