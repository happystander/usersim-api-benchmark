"""Optional fine-tuning scaffold; no training is launched by evaluation commands."""
import _bootstrap
import argparse
import json
import random
from pathlib import Path

import torch
from safetensors.torch import save_file
from laya_usersim.context import load_model as load,DEFAULT_MODEL,CONTEXT_LENGTH
from laya.common import QTYPES,build_sequence,collate_items,render_options
from laya_usersim.schema import QUESTIONS
from laya_usersim.state import render_state
from laya_usersim.training import decision_loss


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--train',default='data/processed/kuairand_pilot/train.jsonl')
    p.add_argument('--validation',default='data/processed/kuairand_pilot/calibration.jsonl')
    p.add_argument('--model',default=DEFAULT_MODEL)
    p.add_argument('--out',required=True)
    p.add_argument('--objective',choices=['ce','rlcd'],default='ce')
    p.add_argument('--max-len',type=int,choices=[CONTEXT_LENGTH],default=CONTEXT_LENGTH)
    p.add_argument('--batch-size',type=int,default=4,help='Question sequences per update')
    p.add_argument('--epochs',type=int,default=1)
    p.add_argument('--max-steps',type=int,default=0)
    p.add_argument('--unfreeze-encoder',action='store_true')
    p.add_argument('--seed',type=int,default=42)
    a=p.parse_args()
    out=Path(a.out)
    if out.exists():raise FileExistsError('Choose a fresh checkpoint directory')
    train=[json.loads(x) for x in Path(a.train).read_text().splitlines()]
    valid=[json.loads(x) for x in Path(a.validation).read_text().splitlines()]
    if not train or not valid or max(e['time_ms'] for e in train)>=min(e['time_ms'] for e in valid):
        raise ValueError('Require nonempty chronological train then validation split')
    for e in train+valid:render_state(e)  # strict history-before-target audit
    torch.set_num_threads(4);torch.manual_seed(a.seed);random.seed(a.seed)
    agent=load(a.model,device='cuda:0')
    if agent.device.type!='cuda':raise RuntimeError('CUDA unavailable')
    if not 256<=a.max_len<=agent.model.encoder.config.max_position_embeddings:raise ValueError('Invalid context length')
    agent.cfg['max_len']=a.max_len
    for param in agent.model.encoder.parameters():param.requires_grad_(a.unfreeze_encoder)
    for param in agent.model.act_head.parameters():param.requires_grad_(False)
    if a.unfreeze_encoder:agent.model.encoder.gradient_checkpointing_enable()
    optimizer=torch.optim.AdamW([
        {'params':[p for n,p in agent.model.named_parameters() if n.startswith('encoder.') and p.requires_grad],'lr':2e-5},
        {'params':[p for n,p in agent.model.named_parameters() if not n.startswith('encoder.') and p.requires_grad],'lr':1e-4}],weight_decay=0.01)
    scaler=torch.amp.GradScaler('cuda',enabled=agent.dtype==torch.float16)

    def items(examples):
        for e in examples:
            state=render_state(e)
            for key,qdef in QUESTIONS.items():
                label=e['labels'].get(key)
                if label is None:continue
                q=agent._to_internal(qdef)
                ids,markers=build_sequence(agent.tok,state,q,a.max_len,agent.cfg['head_max_len'])
                k=len(render_options(q));target=[0.0]*k;target[int(label)]=1.0
                yield {'ids':ids,'markers':markers,'qtype':QTYPES[q['t']],'target':target}

    def batches(examples):
        chunk=[]
        for it in items(examples):
            chunk.append(it)
            if len(chunk)==a.batch_size:
                yield collate_items([chunk],agent.tok.pad_token_id);chunk=[]
        if chunk:yield collate_items([chunk],agent.tok.pad_token_id)

    def loss(batch,objective):
        b={k:v.to(agent.device) if isinstance(v,torch.Tensor) else v for k,v in batch.items()}
        with torch.autocast('cuda',dtype=agent.dtype):
            z,_=agent.model(**{k:b[k] for k in ['input_ids','attention_mask','marker_pos','marker_mask','qtype']})
        return decision_loss(z,b['target'],b['marker_mask'],b['qtype'],objective)

    out.mkdir(parents=True)
    (out/'run_config.json').write_text(json.dumps(vars(a),indent=2)+'\n')
    steps=0
    with (out/'training.jsonl').open('w') as log:
        for epoch in range(a.epochs):
            random.shuffle(train);agent.model.train()
            if not a.unfreeze_encoder:agent.model.encoder.eval()
            for batch in batches(train):
                optimizer.zero_grad(set_to_none=True)
                l=loss(batch,a.objective)
                if not torch.isfinite(l):raise FloatingPointError('Nonfinite training loss')
                scaler.scale(l).backward();scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_([p for p in agent.model.parameters() if p.requires_grad],1.0)
                scaler.step(optimizer);scaler.update();steps+=1
                record={'epoch':epoch,'step':steps,'loss':l.item()}
                log.write(json.dumps(record)+'\n');log.flush()
                if steps%25==0:print(record,flush=True)
                if a.max_steps and steps>=a.max_steps:break
            if a.max_steps and steps>=a.max_steps:break
    agent.model.eval();total,count=0.0,0
    with torch.inference_mode():
        for batch in batches(valid):
            n=len(batch['input_ids']);total+=loss(batch,'ce').item()*n;count+=n
    agent.cfg['temperature']=[1.0,1.0,1.0];agent.cfg['temperature_by_options']={}
    agent.cfg['recommendation_training']={'objective':a.objective,'steps':steps,'encoder_trainable':a.unfreeze_encoder,'calibration_fitted':False}
    agent.model.temperature.fill_(1.0)
    save_file({k:v.detach().cpu().contiguous() for k,v in agent.model.state_dict().items()},str(out/'model.safetensors'))
    agent.model.encoder.config.save_pretrained(out/'encoder');agent.tok.save_pretrained(out/'tokenizer')
    (out/'rl_agent_config.json').write_text(json.dumps(agent.cfg,indent=2)+'\n')
    (out/'validation.json').write_text(json.dumps({'question_weighted_nll':total/count,'n_questions':count,'calibration_fitted':False},indent=2)+'\n')
    print(f'Saved {out}; validation NLL={total/count:.6f}; probabilities still require independent calibration.')


if __name__=='__main__':main()
