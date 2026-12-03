"""Check the adapter against official SDK on the same real input."""
import _bootstrap
import json
from pathlib import Path
import torch
from laya_usersim.runtime import Simulator
from laya_usersim.schema import QUESTIONS
from laya_usersim.state import render_state
from laya_usersim.context import DEFAULT_MODEL,CONTEXT_LENGTH

torch.set_num_threads(4)
e=json.loads(Path('data/processed/kuairand_pilot/test.jsonl').read_text().splitlines()[0])
s=Simulator(DEFAULT_MODEL,CONTEXT_LENGTH,'cuda:0',question_batch=1)
ours=s.predict(e)
official={'answers':{}}
for key,question in QUESTIONS.items():
    official['answers'].update(s.agent.predict(render_state(e),{key:question})['answers'])
differences={}
for key,q in QUESTIONS.items():
    if q['type']=='noul': differences[key]=abs(ours['predictions'][key]-official['answers'][key]['noul'])
    else: differences[key]=max(abs(v-official['answers'][key]['probabilities'][str(i)]) for i,v in enumerate(ours['predictions'][key]))
assert max(differences.values()) <= 0.000051, differences
result={'max_len':CONTEXT_LENGTH,'actual_sequence_lengths':ours['sequence_lengths'],'official_sdk_max_absolute_difference':max(differences.values()),'expected_rounding_tolerance':0.000051,'differences':differences,'device':str(s.agent.device),'passed':True}
Path('results/runtime_8k_verification.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
