"""One candidate plus real prior history -> all behavior probabilities."""
import _bootstrap
import argparse
import json
from pathlib import Path
import torch
from laya_usersim.runtime import Simulator
from laya_usersim.context import DEFAULT_MODEL,CONTEXT_LENGTH

p=argparse.ArgumentParser()
p.add_argument('--input',required=True,help='JSON object using example schema')
p.add_argument('--model',default=DEFAULT_MODEL)
p.add_argument('--max-len',type=int,choices=[CONTEXT_LENGTH],default=CONTEXT_LENGTH)
p.add_argument('--device',default='cuda:0')
p.add_argument('--schema',default=None,help='Prepared dataset directory; saved checkpoints discover their own schema automatically')
a=p.parse_args()
torch.set_num_threads(4)
model=Simulator(a.model,a.max_len,a.device,schema_path=a.schema)
result=model.predict(json.loads(Path(a.input).read_text()))
print(json.dumps(result,ensure_ascii=False,indent=2))
