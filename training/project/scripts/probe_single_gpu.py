"""Short real optimizer-step benchmark. Never writes to the source checkpoint."""
import _bootstrap
import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
from laya_usersim.context import load_model as load,CONTEXT_LENGTH,DEFAULT_MODEL
from laya.common import collate_items
from laya_usersim.packed_data import PackedQuestions
from laya_usersim.training import decision_loss

p=argparse.ArgumentParser()
p.add_argument('--checkpoint',required=True)
p.add_argument('--batch',type=int,required=True)
p.add_argument('--out',required=True)
p.add_argument('--steps',type=int,default=4)
p.add_argument('--max-len',type=int,choices=[CONTEXT_LENGTH],default=CONTEXT_LENGTH)
a=p.parse_args()
torch.set_num_threads(4);torch.manual_seed(123)
result={'batch':a.batch,'checkpoint':a.checkpoint,'max_len':a.max_len,'steps':a.steps,'success':False}
try:
    agent=load(a.checkpoint,device='cuda:0');model=agent.model
    result['attention_implementation']=model.encoder.config._attn_implementation
    model.encoder.config.reference_compile=False
    model.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False});model.train()
    optimizer=torch.optim.AdamW([{'params':[v for n,v in model.named_parameters() if n.startswith('encoder.')],'lr':2.5e-5},{'params':[v for n,v in model.named_parameters() if not n.startswith('encoder.')],'lr':1e-4}],weight_decay=.01)
    scaler=torch.amp.GradScaler('cuda',init_scale=128.)
    if (Path(a.checkpoint)/'trainer_state.pt').exists():
        saved=torch.load(Path(a.checkpoint)/'trainer_state.pt',map_location='cpu',weights_only=False)
        optimizer.load_state_dict(saved['optimizer']);scaler.load_state_dict(saved['scaler']);del saved
    result['restored_optimizer']=(Path(a.checkpoint)/'trainer_state.pt').exists()
    ds=PackedQuestions('data/processed/kuairand_temporal_v1','train',DEFAULT_MODEL,a.max_len,example_limit=512)
    timings=[];successful=0
    torch.cuda.reset_peak_memory_stats()
    for step in range(a.steps):
        batch=collate_items([[ds[(i+step*a.batch)%len(ds)] for i in range(a.batch)]],ds.pad_id)
        b={k:v.cuda() for k,v in batch.items() if isinstance(v,torch.Tensor)}
        padding=a.max_len-b['input_ids'].shape[1]
        if padding:
            b['input_ids']=torch.nn.functional.pad(b['input_ids'],(0,padding),value=ds.pad_id)
            b['attention_mask']=torch.nn.functional.pad(b['attention_mask'],(0,padding),value=0)
        result.setdefault('actual_batch_lengths',[]).append(int(b['input_ids'].shape[1]))
        torch.cuda.synchronize();start=time.perf_counter();optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.float16):z,act=model(**{k:b[k] for k in ['input_ids','attention_mask','marker_pos','marker_mask','qtype']})
        base_loss=decision_loss(z,b['target'],b['marker_mask'],b['qtype'],'rlcd',sigma=.4)
        # Keep upstream's zero-gradient connection without overflowing a FP16 batch sum.
        loss=base_loss+0*act.float().sum()
        if not torch.isfinite(loss):
            result['nonfinite_diagnostics']={'step':step,'base_loss':float(base_loss.detach()),'logits_finite':bool(torch.isfinite(z).all()),'act_finite':bool(torch.isfinite(act).all()),'act_abs_max':float(act.detach().abs().max()),'act_fp16_sum':float(act.detach().sum()),'act_fp32_sum':float(act.detach().float().sum())}
            raise FloatingPointError('Nonfinite loss')
        scaler.scale(loss).backward();scaler.unscale_(optimizer);torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        scale=scaler.get_scale();scaler.step(optimizer);scaler.update();successful+=scaler.get_scale()>=scale
        torch.cuda.synchronize();timings.append(time.perf_counter()-start)
    free,total=torch.cuda.mem_get_info()
    result.update({'success':successful>=2,'successful_updates':int(successful),'max_allocated_GiB':torch.cuda.max_memory_allocated()/2**30,'max_reserved_GiB':torch.cuda.max_memory_reserved()/2**30,'free_GiB_after_step':free/2**30,'device_total_GiB':total/2**30,'steady_step_seconds':float(np.median(timings[1:])),'sequences_per_second':a.batch/float(np.median(timings[1:])),'last_loss':float(loss.detach())})
except torch.cuda.OutOfMemoryError as exc:
    result.update({'oom':True,'error':str(exc)[:800]})
except FloatingPointError as exc:
    result.update({'error':str(exc)})
Path(a.out).parent.mkdir(parents=True,exist_ok=True)
Path(a.out).write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2),flush=True)
