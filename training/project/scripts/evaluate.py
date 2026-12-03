import _bootstrap
import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
import transformers

from laya_usersim.metrics import binary_metrics, ordinal_metrics
from laya_usersim.runtime import Simulator
from laya_usersim.schema import BINARY, ORDINAL, QUESTIONS
from laya_usersim.context import DEFAULT_MODEL,CONTEXT_LENGTH


def summarize(records):
    result={"n_examples":len(records),"binary":{},"ordinal":{}}
    for action in BINARY:
        rows=[r for r in records if r['labels'][action] is not None]
        y=[r['labels'][action] for r in rows]
        methods={"laya":[r['predictions'][action] for r in rows]}
        for method in records[0]['baselines']:
            methods[method]=[r['baselines'][method][action] for r in rows]
        result['binary'][action]={method:binary_metrics(y,p) for method,p in methods.items()}
    for action in ORDINAL:
        rows=[r for r in records if r['labels'][action] is not None]
        y=[r['labels'][action] for r in rows]
        result['ordinal'][action]={"laya":ordinal_metrics(y,[r['predictions'][action] for r in rows]),"global":ordinal_metrics(y,[r['ordinal_baseline'][action] for r in rows])}
    lengths=[max(r['sequence_lengths']) for r in records]
    result['runtime']={"forward_seconds_total":sum(r['forward_seconds'] for r in records),"forward_seconds_p50":float(np.median([r['forward_seconds'] for r in records])),"sequence_length_mean":float(np.mean(lengths)),"sequence_length_max":max(lengths),"examples_with_truncation":sum(r['truncated_questions']>0 for r in records)}
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',default='data/processed/kuairand_pilot/test.jsonl')
    p.add_argument('--model',default=DEFAULT_MODEL)
    p.add_argument('--out',required=True)
    p.add_argument('--max-len',type=int,choices=[CONTEXT_LENGTH],default=CONTEXT_LENGTH)
    p.add_argument('--history',type=int,default=64)
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--question-batch',type=int,default=2)
    p.add_argument('--no-content',action='store_true')
    p.add_argument('--device',default='cuda:0')
    a=p.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(42)
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    if (out/'predictions.jsonl').exists(): raise FileExistsError('Use a fresh output directory; preserve previous evidence')
    examples=[json.loads(line) for line in Path(a.data).read_text().splitlines()]
    if a.limit: examples=examples[:a.limit]
    manifest={**vars(a),'data_sha256':hashlib.sha256(Path(a.data).read_bytes()).hexdigest(),'model_lock':json.loads(Path('configs/model_lock.json').read_text()),'python':platform.python_version(),'torch':torch.__version__,'transformers':transformers.__version__,'cuda_visible_devices':__import__('os').environ.get('CUDA_VISIBLE_DEVICES'),'time':time.strftime('%Y-%m-%dT%H:%M:%S%z'),'zero_shot':True}
    (out/'config.json').write_text(json.dumps(manifest,indent=2)+'\n')
    (out/'questions.json').write_text(json.dumps(QUESTIONS,indent=2)+'\n')
    simulator=Simulator(a.model,a.max_len,a.device,a.question_batch)
    records=[]
    with (out/'predictions.jsonl').open('w') as f:
        for i,example in enumerate(examples):
            pred=simulator.predict(example,a.history,not a.no_content)
            pred.update({key:example[key] for key in ['event_id','user_id','labels','baselines','ordinal_baseline']})
            records.append(pred)
            f.write(json.dumps(pred,allow_nan=False)+'\n');f.flush()
            if i%25==0: print(f'{i+1}/{len(examples)} len={max(pred["sequence_lengths"])} forward={pred["forward_seconds"]:.3f}s',flush=True)
    summary=summarize(records)
    (out/'metrics.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__': main()
