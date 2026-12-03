"""Independent read-only cross-split and test-path audit for exported baselines."""
from __future__ import annotations
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
from prepare_benchmark import OOD4,RATING,digest,require,rows,write_json,audit_isolation,FORBIDDEN_TARGET_KEYS


def audit(data):
    data=Path(data).resolve();manifest=json.loads((data/'manifest.json').read_text());seal=json.loads((data/'COMPLETE').read_text())
    require(seal['manifest_sha256']==digest(data/'manifest.json'),'Changed benchmark manifest')
    labels={};ranges={};forbidden={};proofs={};input_safety={}
    splits=['train','validation','test']+(['source_test'] if (data/'source_test/COMPLETE').exists() else [])
    for split in splits:
        if split=='source_test':
            spec=json.loads((data/split/'manifest.json').read_text());require(json.loads((data/split/'COMPLETE').read_text())['manifest_sha256']==digest(data/split/'manifest.json'),'Changed source test seal')
        else:spec=manifest['splits'][split]
        for kind in ('inputs','labels'):require(digest(data/split/(kind+'.jsonl'))==spec[kind]['sha256'],'Changed exported split '+split+'/'+kind)
        labs=list(rows(data/split/'labels.jsonl'));labels[split]=labs
        require(len({r['row_uid'] for r in labs})==len(labs)==spec['rows'],'Repeated or absent split labels')
        uids=set();counts=Counter()
        for inp in rows(data/split/'inputs.jsonl'):
            require(not {'label','label_index','answer_index','gold_rating','target_rating','_provenance'}.intersection(inp),'Top-level GT leaked into inference input')
            require(not FORBIDDEN_TARGET_KEYS.intersection(inp.get('target_item',{})),'Target feedback/review leaked')
            require(not {'label','label_index','answer_index','gold_rating','source_target_raw_feedback','selection_stratum'}.intersection(inp['metadata_sanitized']),'Metadata contains target outcome')
            require(inp['row_uid'] not in uids,'Repeated input UID');uids.add(inp['row_uid']);counts[inp['domain']]+=1
        require(uids=={r['row_uid'] for r in labs},'Input/label UIDs disagree')
        input_safety[split]={'n_questions':len(labs),'domains':dict(counts),'all_UIDs_preserved':True,'target_feedback_or_review_fields':0,'GT_fields_in_inference_input':0}
        bounds={}
        for r in labs:
            q=r['_provenance'];v=q.get('target_timestamp');u=q['user_key']
            if v is not None:
                lo,hi=bounds.get(u,(v,v));bounds[u]=(min(lo,v),max(hi,v))
        ranges[split]=bounds;proofs[split]=dict(Counter(r['_provenance']['history_time_proof'] for r in labs))
        if split in ('test','source_test'):forbidden[str(data/split/'labels.jsonl')]=spec['labels']['sha256']
    pairs=audit_isolation({s:labels[s] for s in ('train','validation','test')})
    for a,b in [('train','source_test'),('validation','source_test')]:
        if b not in labels:continue
        overlap={k:len({r['_provenance'].get(k) for r in labels[a] if r['_provenance'].get(k) is not None}&{r['_provenance'].get(k) for r in labels[b] if r['_provenance'].get(k) is not None}) for k in ('event_key','time_prefix_key','user_key','visible_history_sha256')}
        overlap['row_uid']=len({r['row_uid'] for r in labels[a]}&{r['row_uid'] for r in labels[b]});require(overlap['event_key']==overlap['time_prefix_key']==overlap['row_uid']==0,'Source test target overlaps fitting splits');pairs['pairs'][a+'__'+b]=overlap
    temporal={}
    for a,b in [('train','validation'),('train','source_test'),('validation','source_test')]:
        if b not in ranges:continue
        shared=ranges[a].keys()&ranges[b].keys();bad=sum(ranges[a][u][1]>=ranges[b][u][0] for u in shared)
        temporal[a+'__'+b]={'shared_users':len(shared),'earlier_split_max_not_before_later_split_min':bad};require(bad==0,'Cross-split user time reversal')
    forbidden.update(manifest['test_forbidden_paths'])
    if 'source_test' in splits:forbidden.update(json.loads((data/'source_test/manifest.json').read_text())['test_forbidden_paths'])
    # Original candidate/native files may embed labels or raw target feedback.
    # Bind them explicitly even though fitting has a strict export allowlist.
    extra={}
    m=json.loads((OOD4/'manifest.json').read_text())
    for info in m['domains'].values():
        directory=Path(info['path']);dm=json.loads((directory/'manifest.json').read_text());p=Path(dm['source']['path']);require(digest(p)==dm['source']['sha256'],'Changed OOD candidate source');extra[str(p)]=dm['source']['sha256']
        for name in ('records.jsonl','selected_sources.jsonl'):
            p=directory/name
            if p.exists():extra[str(p.resolve())]=digest(p)
    for info in json.loads((RATING/'manifest.json').read_text())['domains'].values():
        source=info['source'];p=Path(source['path']);require(digest(p)==source['sha256'],'Changed rating target source');extra[str(p)]=source['sha256']
    forbidden.update(extra)
    result={'schema':'usersim_baseline_independent_isolation_audit_v1','status':'PASS','parent_manifest_sha256':digest(data/'manifest.json'),
      'input_safety':input_safety,'cross_split':pairs,'per_user_temporal_order':temporal,'history_time_proofs':proofs,
      'training_allowlist':{manifest['splits'][s][k]['path']:manifest['splits'][s][k]['sha256'] for s in ('train','validation') for k in ('inputs','labels')},
      'test_forbidden_paths':forbidden,'labels_never_used_for_fitting_or_feature_selection_by_audit':True,
      'limitations':['MIND supplies clicked-only prior history; cannot infer real CTR denominator.','Tenrec uses source-order evidence only, no individual timestamps; research mirror subset, no semantic titles.','KuaiSAR train/native preserves original possible incomplete final history row; adapters must count/skip incomplete JSON, not invent values.','MovieLens/KuaiSAR source-test pools existed in historical project development; no never-seen-development claim.','Binary/ordinal balanced OOD sampling is not the natural-population calibration distribution.'],
      'source_sha256':digest(__file__)}
    out=data.parent/'audits';write_json(out/'independent_isolation.json',result);write_json(out/'independent_isolation.COMPLETE',{'sha256':digest(out/'independent_isolation.json'),'parent_manifest_sha256':digest(data/'manifest.json')})
    print(json.dumps({'status':'PASS','splits':{k:v['n_questions'] for k,v in input_safety.items()},'forbidden_paths':len(forbidden),'audit':str(out/'independent_isolation.json')}),flush=True)
    return result

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,default=Path('/data3/lyq/usersim_baselines_20261022/runs/data'));a=ap.parse_args();audit(a.data)
