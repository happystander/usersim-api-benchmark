"""Build GT-blind Decider inputs for the author's exact SID evaluation split."""
import argparse
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'vendor/decider')]
from decider_usersim.sidreasoner_rerank import write_sid_cache
from amazon_rerank_campaign_common import read, digest, require


def rows(path):
    with Path(path).open() as handle:
        for line in handle: yield __import__('json').loads(line)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('data','rankings','model','out','labels-out'):p.add_argument('--'+key,required=True)
    p.add_argument('--split',choices=('train','validation','test'),required=True)
    p.add_argument('--seed',type=int,default=42)
    a=p.parse_args(argv);data=Path(a.data).resolve();rank=Path(a.rankings).resolve();model=Path(a.model).resolve()
    from transformers import AutoTokenizer
    manifest=read(data/'manifest.json');require(manifest['schema']=='sidreasoner_tiger_data_v1','Wrong author-split corpus')
    marker=read(rank.parent/'COMPLETE');require(marker['status']=='PASS','Natural ranking must finish first')
    for name,sha in marker.get('files_sha256',{}).items():require(digest(rank.parent/name)==sha,'Ranking seal changed')
    raw=data/(a.split+'.jsonl');catalog=data/'catalog.json'
    evidence={str(path):digest(path) for path in (raw,catalog,data/'manifest.json',data/'COMPLETE',rank,rank.parent/'COMPLETE')}
    for name in ('src/decider_usersim/sidreasoner_rerank.py','scripts/build_decider_sidreasoner_cache.py','vendor/decider/decider/prompt.py'):
        evidence[str(ROOT/name)]=digest(ROOT/name)
    result=write_sid_cache(rows(raw),rows(rank),read(catalog),AutoTokenizer.from_pretrained(model,local_files_only=True),
        a.out,a.labels_out,seed=a.seed,evidence=evidence,
        tokenizer_pins={name:digest(model/name) for name in ('tokenizer.json','tokenizer_config.json')})
    require(result['n_questions']==manifest['counts'][a.split],'Author split was partially packed')
    print({'status':'PASS','n_questions':result['n_questions'],'out':a.out})


if __name__=='__main__':main()
