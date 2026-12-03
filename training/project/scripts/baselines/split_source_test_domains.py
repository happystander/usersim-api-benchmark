"""Copy sealed source-test rows into exact per-domain scoring cohorts."""
from __future__ import annotations
import argparse
from collections import Counter
import itertools
import json
from pathlib import Path
from prepare_benchmark import digest,require,write_json

def split_domains(data):
    data=Path(data).resolve();source=data/'source_test';manifest=json.loads((source/'manifest.json').read_text())
    require(json.loads((source/'COMPLETE').read_text())['manifest_sha256']==digest(source/'manifest.json'),'Unsealed combined source test')
    for k in ('inputs','labels'):require(digest(source/(k+'.jsonl'))==manifest[k]['sha256'],'Changed combined source test')
    counts=Counter();seen=set();handles={};directories={}
    for domain in ('movielens','kuaisar'):
        out=source/domain;out.mkdir(exist_ok=True);require(not (out/'READY.json').exists(),'Refuse to overwrite domain test')
        directories[domain]=out;handles[domain]=[(out/k).open('w') for k in ('inputs.jsonl','labels.jsonl')]
    try:
        with (source/'inputs.jsonl').open() as fi,(source/'labels.jsonl').open() as fl:
            for il,ll in itertools.zip_longest(fi,fl):
                require(il is not None and ll is not None,'Different source input/label lengths')
                inp,lab=json.loads(il),json.loads(ll);uid=inp['row_uid'];domain=inp['domain']
                require(uid==lab['row_uid'] and uid not in seen and domain in handles,'Invalid/repeated source test row')
                require(not {'label','label_index','answer_index','_provenance'}.intersection(inp),'Inference input contains GT')
                seen.add(uid);counts[domain]+=1;handles[domain][0].write(il);handles[domain][1].write(ll)
    finally:
        for hs in handles.values():
            for h in hs:h.close()
    require(dict(counts)==manifest['domains'] and len(seen)==manifest['rows'],'Lost fixed test queries')
    result={}
    for domain,out in directories.items():
        info={'schema':'usersim_baseline_source_test_domain_v1','domain':domain,'rows':counts[domain],
          'combined_manifest_sha256':digest(source/'manifest.json'),'selection':'Exact domain partition, no GT-class filtering or resampling.',
          'historical_contamination_scope':manifest['historical_contamination_scope'],'source_sha256':digest(__file__)}
        for k in ('inputs','labels'):
            p=out/(k+'.jsonl');info[k]={'path':str(p),'sha256':digest(p),'bytes':p.stat().st_size,'rows':counts[domain]}
        write_json(out/'READY.json',info);write_json(out/'manifest.json',info);write_json(out/'COMPLETE',{'manifest_sha256':digest(out/'manifest.json')});result[domain]=info
    write_json(source/'domain_partition.json',result);write_json(source/'domain_partition.COMPLETE',{'sha256':digest(source/'domain_partition.json'),'combined_manifest_sha256':digest(source/'manifest.json')})
    print(json.dumps({'domain_partition':'COMPLETE','counts':dict(counts)}),flush=True)
    return result

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,default=Path('/data3/lyq/usersim_baselines_20261022/runs/data'));a=ap.parse_args();split_domains(a.data)
