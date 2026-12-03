"""Compare 8k SDPA/FlashAttention2 predictions and gradients with identical weights."""
import _bootstrap
import gc,json,tempfile
from pathlib import Path
import torch
from laya.common import collate_items
from laya_usersim.context import load_model,DEFAULT_MODEL,CONTEXT_LENGTH
from laya_usersim.packed_data import PackedQuestions
from laya_usersim.training import decision_loss

torch.set_num_threads(4);torch.manual_seed(42)
ds=PackedQuestions('data/processed/kuairand_temporal_v1','train',DEFAULT_MODEL,example_limit=4)
batch=collate_items([[ds[0],ds[11]]],ds.pad_id)
padding=CONTEXT_LENGTH-batch['input_ids'].shape[1]
batch['input_ids']=torch.nn.functional.pad(batch['input_ids'],(0,padding),value=ds.pad_id)
batch['attention_mask']=torch.nn.functional.pad(batch['attention_mask'],(0,padding),value=0)
b={k:v.cuda() for k,v in batch.items() if isinstance(v,torch.Tensor)}
outputs={}
temporary=tempfile.TemporaryDirectory(prefix='laya-attention-verification-')
alternative=Path(temporary.name)
for name in ['model.safetensors','encoder','tokenizer']:
    alternative.joinpath(name).symlink_to((Path(DEFAULT_MODEL)/name).resolve(),target_is_directory=name!='model.safetensors')
cfg=json.loads((Path(DEFAULT_MODEL)/'rl_agent_config.json').read_text());cfg['attn_implementation']='flash_attention_2'
(alternative/'rl_agent_config.json').write_text(json.dumps(cfg))
for path in ['models/laya-multilingual',str(alternative)]:
    agent=load_model(path);model=agent.model;model.eval();model.encoder.config.reference_compile=False
    names=['encoder.layers.0.attn.Wqkv.weight','scorer.3.weight']
    params=dict(model.named_parameters())
    with torch.autocast('cuda',dtype=torch.float16):z,_=model(**{k:b[k] for k in ['input_ids','attention_mask','marker_pos','marker_mask','qtype']})
    loss=decision_loss(z,b['target'],b['marker_mask'],b['qtype'],'ce')
    grads=torch.autograd.grad(loss,[params[n] for n in names])
    outputs[model.encoder.config._attn_implementation]={'probs':z.detach().float().softmax(-1).cpu(),'loss':float(loss.detach()),'grads':[g.detach().float().flatten().cpu() for g in grads]}
    del z,loss,grads,params,model,agent;gc.collect();torch.cuda.empty_cache()
a=outputs['sdpa'];b=outputs['flash_attention_2']
cos=[float(torch.nn.functional.cosine_similarity(x,y,dim=0)) for x,y in zip(a['grads'],b['grads'])]
rel=[float(torch.linalg.vector_norm(x-y)/torch.linalg.vector_norm(x).clamp_min(1e-12)) for x,y in zip(a['grads'],b['grads'])]
delta=float((a['probs']-b['probs']).abs().max())
result={'max_len':CONTEXT_LENGTH,'actual_shape':list(batch['input_ids'].shape),'max_probability_difference':delta,'loss_sdpa':a['loss'],'loss_fa2':b['loss'],'gradient_parameter_names':names,'gradient_cosines':cos,'gradient_relative_l2_errors':rel,'thresholds':{'max_probability_difference':.01,'min_gradient_cosine':.995,'max_gradient_relative_error':.05},'passed':delta<.01 and min(cos)>.995 and max(rel)<.05}
Path('results/attention_8k_verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2),flush=True)
temporary.cleanup()
assert result['passed'],result
