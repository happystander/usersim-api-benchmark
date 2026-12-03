"""Official Laya notebook RLCD+CE, adapted to chronological recommendation data and DDP."""
import _bootstrap
import argparse
from datetime import timedelta
from functools import partial
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader,DistributedSampler,Subset
from safetensors.torch import save_file,load_file
from laya_usersim.context import load_model as load,DEFAULT_MODEL,CONTEXT_LENGTH,require_context
from laya.common import collate_items
from laya_usersim.packed_data import PackedQuestions
from laya_usersim.training import decision_loss
from laya_usersim.metrics import binary_metrics,ordinal_metrics
from laya_usersim.resume import CursorDistributedSampler,checkpoint_cursor,ContinuedCosine
from laya_usersim.monitor import update_monitor
from laya_usersim.validation import summarize_records
from laya_usersim.subset import training_selection,load_training_indices,validate_resume_selection


def collate(items,pad_id):return collate_items([items],pad_id)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',default='data/processed/kuairand_temporal_v1')
    p.add_argument('--model',default=DEFAULT_MODEL)
    p.add_argument('--out',required=True)
    p.add_argument('--epochs',type=int,default=4)
    p.add_argument('--max-len',type=int,choices=[CONTEXT_LENGTH],default=CONTEXT_LENGTH)
    p.add_argument('--micro-batch',type=int,default=8)
    p.add_argument('--grad-accum',type=int,default=4)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--train-examples',type=int,default=0,help='Training exposure count; random unless --train-indices is supplied. Zero uses all or the fixed selection. Keeps all available behavior questions.')
    p.add_argument('--train-indices',default='',help='Fixed original train target indices .npy, accompanied by selection.json provenance.')
    p.add_argument('--validation-examples',type=int,default=2048)
    p.add_argument('--calibration-examples',type=int,default=4096)
    p.add_argument('--test-examples',type=int,default=20000)
    p.add_argument('--eval-every',type=int,default=2000)
    p.add_argument('--save-every',type=int,default=1000)
    p.add_argument('--log-every',type=int,default=10)
    p.add_argument('--max-updates',type=int,default=0,help='Smoke test only; zero uses all four epochs')
    p.add_argument('--resume',default='')
    p.add_argument('--allow-layout-change',action='store_true')
    p.add_argument('--eval-on-resume',action='store_true')
    p.add_argument('--eval-before-training',action='store_true',help='Record released-weight zero-shot metrics on the same validation set before any updates')
    p.add_argument('--bootstrap-repeats',type=int,default=100)
    p.add_argument('--initial-loss-scale',type=float,default=65536.,help='FP16 numerical scale; automatically adapted by GradScaler')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--smoke',action='store_true',help='Skip final calibration/test; never use smoke weights as final')
    a=p.parse_args()
    if a.train_examples<0:p.error('--train-examples must be nonnegative')
    require_context(a.max_len)
    selected_indices=selection_provenance=None
    if a.train_indices:
        selected_indices,selection_provenance=load_training_indices(a.train_indices,a.data,a.train_examples)
    rank=int(os.environ.get('RANK',0));world=int(os.environ.get('WORLD_SIZE',1));local=int(os.environ.get('LOCAL_RANK',0))
    torch.cuda.set_device(local);device=torch.device('cuda',local)
    if world>1:dist.init_process_group('nccl',timeout=timedelta(minutes=60),device_id=device)
    def barrier():
        if world>1:dist.barrier()
    out=Path(a.out)
    if rank==0:
        if out.exists() and not a.resume:raise FileExistsError('Use a fresh run directory, or --resume a complete checkpoint')
        out.mkdir(parents=True,exist_ok=True)
    barrier()
    torch.set_num_threads(2);torch.manual_seed(a.seed+rank);torch.cuda.manual_seed_all(a.seed+rank);random.seed(a.seed+rank);np.random.seed(a.seed+rank)
    # Rank 0 initializes disk caches before other ranks open the same files.
    if rank!=0:barrier()
    datasets={}
    for name,limit in [('train',a.train_examples),('validation',a.validation_examples),('calibration',a.calibration_examples),('test',a.test_examples)]:
        if rank==0:print(json.dumps({'event':'data_loading','split':name,'data':a.data}),flush=True)
        datasets[name]=PackedQuestions(a.data,name,a.model,a.max_len,example_limit=limit,seed=a.seed,example_indices=selected_indices if name=='train' else None)
        if rank==0:print(json.dumps({'event':'data_ready','split':name,'exposures':len(datasets[name].selected_examples),'questions':len(datasets[name])}),flush=True)
    if rank==0:barrier()
    data_manifest=json.loads((Path(a.data)/'manifest.json').read_text())
    train=datasets['train'];sampler=CursorDistributedSampler(train,num_replicas=world,rank=rank,seed=a.seed)
    if a.train_examples>len(train.targets):raise ValueError('--train-examples exceeds available training exposures')
    selection,data_manifest=training_selection(train,data_manifest,a.seed,selection_provenance)
    source_config=None
    if a.resume:
        ckpt=Path(a.resume)
        if not (ckpt/'COMPLETE').exists():raise ValueError('Checkpoint is incomplete')
        source_config=json.loads((ckpt.parents[1]/'run_config.json').read_text())
        if source_config['seed']!=a.seed or source_config['epochs']!=a.epochs:raise ValueError('Resume requires unchanged epoch plan and shuffle seed')
        validate_resume_selection(source_config,selection,a.train_examples)
        if source_config['max_len']!=a.max_len or source_config['data_manifest_sha256']!=hashlib.sha256((Path(a.data)/'manifest.json').read_bytes()).hexdigest():raise ValueError('Resume requires unchanged context/data')
    loader=DataLoader(train,batch_size=a.micro_batch,sampler=sampler,num_workers=a.workers,pin_memory=True,persistent_workers=a.workers>0,collate_fn=partial(collate,pad_id=train.pad_id))
    agent=load(a.model,device=str(device));model=agent.model
    if agent.device!=device:raise RuntimeError('GPU placement failed')
    if not 256<=a.max_len<=model.encoder.config.max_position_embeddings:raise ValueError('Unsupported context length')
    model.encoder.config.reference_compile=False
    model.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    model.head_checkpointing=True  # Present in upstream API; current upstream head forward does not use it.
    agent.cfg['max_len']=a.max_len;agent.cfg['head_max_len']=256
    optimizer=torch.optim.AdamW([
        {'params':[v for n,v in model.named_parameters() if n.startswith('encoder.')],'lr':2.5e-5},
        {'params':[v for n,v in model.named_parameters() if not n.startswith('encoder.')],'lr':1e-4}],weight_decay=0.01)
    updates_per_epoch=math.ceil(len(loader)/a.grad_accum);total_updates=updates_per_epoch*a.epochs
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=total_updates,eta_min=1e-6)
    scaler=torch.amp.GradScaler('cuda',enabled=True,init_scale=a.initial_loss_scale)
    state={'update':0,'epoch':0,'next_batch':0,'epoch_question_offset':0,'best_nll':float('inf'),'best_checkpoint':None}
    resume_info=None
    if a.resume:
        ckpt=Path(a.resume)
        if not (ckpt/'COMPLETE').exists():raise ValueError('Checkpoint is incomplete')
        model.load_state_dict(load_file(str(ckpt/'model.safetensors')),strict=True)
        saved=torch.load(ckpt/'trainer_state.pt',map_location='cpu',weights_only=False)
        changed=any(source_config[k]!=v for k,v in [('world_size',world),('micro_batch',a.micro_batch),('grad_accum',a.grad_accum)])
        if changed and not a.allow_layout_change:raise ValueError('Layout changed; require --allow-layout-change')
        optimizer.load_state_dict(saved['optimizer']);scaler.load_state_dict(saved['scaler']);state.update(saved['progress'])
        cursor=checkpoint_cursor(saved['progress'],source_config,len(train));state['epoch_question_offset']=cursor
        effective=world*a.micro_batch*a.grad_accum
        remaining=math.ceil((len(train)-cursor)/effective)+(a.epochs-state['epoch']-1)*updates_per_epoch
        if changed:
            scheduler=ContinuedCosine(optimizer,saved['scheduler'],remaining)
            total_updates=state['update']+remaining
        elif saved['scheduler'].get('kind')=='continued_cosine':
            scheduler=ContinuedCosine(optimizer,saved['scheduler'],remaining);scheduler.load_state_dict(saved['scheduler'])
            total_updates=source_config['total_updates']
        else:scheduler.load_state_dict(saved['scheduler'])
        rng=saved['rng'][min(rank,len(saved['rng'])-1)];torch.set_rng_state(rng['cpu']);torch.cuda.set_rng_state(rng['cuda'],device);random.setstate(rng['python']);np.random.set_state(rng['numpy'])
        resume_info={'source_checkpoint':str(ckpt),'source_world_size':source_config['world_size'],'source_micro_batch':source_config['micro_batch'],'source_grad_accum':source_config['grad_accum'],'source_update':state['update'],'global_epoch_question_cursor':cursor,'layout_changed':changed,'remaining_updates':remaining,'optimizer_and_scaler_restored':True,'cosine_phase_preserved':True,'bitwise_identical_continuation':not changed}
        # A rebuilt DataLoader may consume additional RNG for worker seeding.
        # Optimizer/scheduler/cursor restore does not prove bitwise equivalence.
        resume_info['bitwise_identical_continuation']=False
        del saved
    ddp=DistributedDataParallel(model,device_ids=[local],find_unused_parameters=False) if world>1 else model
    config={**vars(a),'world_size':world,'effective_batch':world*a.micro_batch*a.grad_accum,'n_train_questions':len(train),'updates_per_epoch':updates_per_epoch,'total_updates':total_updates,'objective':'official noisy-logit RLCD + 1.0 CE','group_size':4,'sigma_start':0.4,'sigma_end':0.1,'encoder_lr':2.5e-5,'head_lr':1e-4,'weight_decay':0.01,'scheduler':'cosine eta_min=1e-6','gradient_clip':1.0,'precision':'fp16 with GradScaler','all_encoder_parameters_trainable':True,'official_source':'vendor/laya/notebooks/laya_finetune_typed_decisions_2xT4_kaggle.ipynb','official_source_sha256':hashlib.sha256(Path('vendor/laya/notebooks/laya_finetune_typed_decisions_2xT4_kaggle.ipynb').read_bytes()).hexdigest(),'data_manifest_sha256':hashlib.sha256((Path(a.data)/'manifest.json').read_bytes()).hexdigest(),'model_lock':json.loads(Path('configs/model_lock.json').read_text()),'CUDA_VISIBLE_DEVICES':os.environ.get('CUDA_VISIBLE_DEVICES'),'started':time.strftime('%Y-%m-%dT%H:%M:%S%z')}
    if rank==0:
        config['dataset']=data_manifest['dataset']
        config['action_keys']=train.keys
        config['training_selection']=selection
        config['attention_implementation']=model.encoder.config._attn_implementation
        config['resume_info']=resume_info
        (out/'run_config.json').write_text(json.dumps(config,indent=2)+'\n')
        (out/'data_manifest.json').write_text(json.dumps(data_manifest,indent=2)+'\n')
        np.save(out/'train_selected_indices.npy',np.asarray(train.selected_examples,dtype='<i8'))
        np.save(out/'train_selected_event_ids.npy',train.targets[train.selected_examples,0])
        if selection_provenance is not None:
            (out/'selection_provenance.json').write_text(json.dumps(selection_provenance,indent=2)+'\n')
        shutil.copy2(Path(a.data)/'questions.json',out/'questions.json')
        if (Path(a.data)/'schema.json').exists():shutil.copy2(Path(a.data)/'schema.json',out/'schema.json')
        print(json.dumps({'event':'start','pid':os.getpid(),'world_size':world,'effective_batch':config['effective_batch'],'train_exposures':len(train.selected_examples),'train_questions':len(train),'training_selection':selection,'total_updates':total_updates,'max_len':a.max_len}),flush=True)
    logger=(out/'training.jsonl').open('a') if rank==0 else None

    def move(b):return {k:v.to(device,non_blocking=True) for k,v in b.items() if isinstance(v,torch.Tensor)}

    def evaluate(split,temperatures=None,save_predictions=True,stage=''):
        ds=datasets[split];sub=Subset(ds,list(range(rank,len(ds),world)))
        dl=DataLoader(sub,batch_size=a.micro_batch,num_workers=0,collate_fn=partial(collate,pad_id=ds.pad_id))
        model.eval();nll_sum=0.0;count=0;records=[];eval_start=time.time()
        if rank==0:print(json.dumps({'event':'evaluation_start','split':split,'update':state['update'],'batches_per_rank':len(dl),'questions':len(ds)}),flush=True)
        with torch.inference_mode():
            for eval_batch,batch in enumerate(dl,1):
                b=move(batch)
                with torch.autocast('cuda',dtype=torch.float16):
                    z,_=model(**{k:b[k] for k in ['input_ids','attention_mask','marker_pos','marker_mask','qtype']})
                z=z.float();temp=torch.tensor(temperatures or [1.,1.,1.],device=device)[b['qtype']]
                z=z/temp[:,None];logp=torch.log_softmax(z.masked_fill(~b['marker_mask'],-1e4),-1)
                nll_sum+=float(-(b['target']*logp).sum());count+=len(z)
                probabilities=logp.exp().cpu().numpy();logits=z.cpu().numpy()
                for i,meta in enumerate(batch['meta']):
                    k=int(batch['marker_mask'][i].sum())
                    records.append({'example_index':meta['example_index'],'event_id':meta['event_id'],'question_id':meta['question_id'],'label':meta['label'],'qtype':int(batch['qtype'][i]),'logits':logits[i,:k].tolist(),'probabilities':probabilities[i,:k].tolist()})
                if rank==0 and (eval_batch==1 or eval_batch%50==0 or eval_batch==len(dl)):
                    elapsed=time.time()-eval_start
                    print(json.dumps({'event':'evaluation_progress','split':split,'update':state['update'],'batch':eval_batch,'batches':len(dl),'rank0_questions':count,'elapsed_s':elapsed,'estimated_remaining_s':elapsed/eval_batch*(len(dl)-eval_batch)}),flush=True)
        sums=torch.tensor([nll_sum,count],dtype=torch.float64,device=device)
        if world>1:
            dist.all_reduce(sums)
            gathered=[None]*world if rank==0 else None
            dist.gather_object(records,gathered,dst=0)
            if rank==0:records=[r for part in gathered for r in part]
        metrics={'split':split,'update':state['update'],'n_questions':int(sums[1]),'nll':float(sums[0]/sums[1])}
        if rank==0:
            metrics.update(summarize_records(records,ds,data_manifest,a.bootstrap_repeats,a.seed))
            metrics['prediction_stage']=stage or ('calibrated' if temperatures else 'uncalibrated')
            name=f'{split}_step_{state["update"]:07d}'+(f'_{stage}' if stage else '')
            metric_path=out/(name+'.json');metric_tmp=out/(name+'.json.tmp')
            metric_tmp.write_text(json.dumps(metrics,indent=2,allow_nan=False)+'\n');metric_tmp.replace(metric_path)
            if save_predictions:
                with (out/(name+'_predictions.jsonl')).open('w') as f:
                    for r in records:f.write(json.dumps(r,allow_nan=False)+'\n')
            print(json.dumps({'event':'evaluation',**{k:metrics[k] for k in ['split','update','n_questions','nll','coverage','prediction_stage']}}),flush=True)
            update_monitor()
        model.train()
        return metrics,records if rank==0 else []

    def checkpoint(is_best=False):
        rng={'cpu':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state(device),'python':random.getstate(),'numpy':np.random.get_state()}
        if world>1:
            gathered=[None]*world if rank==0 else None;dist.gather_object(rng,gathered,dst=0)
        else:gathered=[rng]
        path=out/'checkpoints'/f'step_{state["update"]:07d}'
        if is_best:state['best_checkpoint']=str(path)
        if rank==0:
            path.mkdir(parents=True,exist_ok=True)
            save_file({k:v.detach().cpu().contiguous() for k,v in model.state_dict().items()},str(path/'model.safetensors'))
            model.encoder.config.save_pretrained(path/'encoder');agent.tok.save_pretrained(path/'tokenizer')
            cfg={**agent.cfg,'temperature':[1.,1.,1.],'temperature_by_options':{},'fine_tuned':True,'model_name':'laya-'+data_manifest['dataset'].lower()+'-rlcd','recommendation_training':{'update':state['update'],'encoder_trainable':True,'objective':'official_rlcd_ce','calibration_fitted':False,'dataset':data_manifest['dataset']}}
            (path/'rl_agent_config.json').write_text(json.dumps(cfg,indent=2)+'\n')
            for schema_file in ('schema.json','questions.json'):
                if (Path(a.data)/schema_file).exists():shutil.copy2(Path(a.data)/schema_file,path/schema_file)
            if (Path(a.data)/'schema.json').exists():shutil.copy2(out/'data_manifest.json',path/'manifest.json')
            torch.save({'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),'scaler':scaler.state_dict(),'progress':state,'rng':gathered},path/'trainer_state.pt')
            (path/'COMPLETE').write_text('complete\n')
            (out/'latest_checkpoint.txt').write_text(str(path)+'\n')
            if is_best:(out/'best_checkpoint.txt').write_text(str(path)+'\n')
            # Keep the last two resumable checkpoints plus the best validation checkpoint.
            all_paths=sorted((out/'checkpoints').glob('step_*'));keep=set(all_paths[-2:])
            if state['best_checkpoint']:keep.add(Path(state['best_checkpoint']))
            for old in all_paths:
                if old not in keep and (old/'COMPLETE').exists():shutil.rmtree(old)
            print(json.dumps({'event':'checkpoint','path':str(path),'best':is_best}),flush=True)
        barrier()

    if a.eval_before_training and not a.resume:
        cpu_rng=torch.get_rng_state();cuda_rng=torch.cuda.get_rng_state(device)
        evaluate('validation')
        torch.set_rng_state(cpu_rng);torch.cuda.set_rng_state(cuda_rng,device)
    if a.eval_on_resume:
        if not a.resume:raise ValueError('--eval-on-resume requires --resume')
        # Evaluation must not consume the training RNG sequence.
        cpu_rng=torch.get_rng_state();cuda_rng=torch.cuda.get_rng_state(device)
        metrics,_=evaluate('validation')
        torch.set_rng_state(cpu_rng);torch.cuda.set_rng_state(cuda_rng,device)
        if metrics['nll']<state['best_nll']:
            state['best_nll']=metrics['nll'];state['best_checkpoint']=a.resume
            if rank==0:(out/'best_checkpoint.txt').write_text(a.resume+'\n')
        # Both ranks wait until the full validation report has been written.
        barrier()
        if rank==0:
            print(json.dumps({'event':'resume_evaluation_complete','update':state['update'],'nll':metrics['nll'],'next_action':'resume_training','global_epoch_question_cursor':state['epoch_question_offset']}),flush=True)
    start=time.time();last_log=start;resume_epoch=state['epoch'];resume_cursor=state['epoch_question_offset'];stopped=False
    skipped_updates=0;last_logged_update=state['update']
    for epoch in range(resume_epoch,a.epochs):
        epoch_offset=resume_cursor if epoch==resume_epoch else 0
        sampler.set_epoch(epoch,offset=epoch_offset);ddp.train();optimizer.zero_grad(set_to_none=True)
        sigma=0.4+(0.1-0.4)*epoch/max(1,a.epochs-1)
        accum_metrics={'ce':0.,'rl':0.,'reward':0.};accum_count=0
        for batch_index,batch in enumerate(loader):
            group_start=(batch_index//a.grad_accum)*a.grad_accum
            actual_accum=min(a.grad_accum,len(loader)-group_start)
            sync=((batch_index+1)%a.grad_accum==0 or batch_index+1==len(loader))
            import contextlib
            context=ddp.no_sync() if world>1 and not sync else contextlib.nullcontext()
            b=move(batch)
            with context:
                with torch.autocast('cuda',dtype=torch.float16):
                    logits,act=ddp(**{k:b[k] for k in ['input_ids','attention_mask','marker_pos','marker_mask','qtype']})
                loss,details=decision_loss(logits,b['target'],b['marker_mask'],b['qtype'],'rlcd',sigma=sigma,group_size=4,return_metrics=True)
                # Large batches can overflow the FP16 sum even when every act logit is finite.
                loss=loss/actual_accum+0.0*act.float().sum()
                if not torch.isfinite(loss):raise FloatingPointError(f'Nonfinite loss rank={rank} update={state["update"]}')
                scaler.scale(loss).backward()
            for key in accum_metrics:accum_metrics[key]+=details[key]
            accum_count+=1
            if not sync:continue
            scaler.unscale_(optimizer);norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
            old_scale=scaler.get_scale();scaler.step(optimizer);scaler.update()
            skipped=scaler.get_scale()<old_scale
            optimizer.zero_grad(set_to_none=True)
            state['epoch']=epoch;state['next_batch']=batch_index+1
            state['epoch_question_offset']=min(len(train),epoch_offset+(batch_index+1)*a.micro_batch*world)
            if skipped:
                skipped_updates+=1
                if rank==0:print(json.dumps({'event':'amp_update_skipped','scale':scaler.get_scale(),'epoch':epoch,'batch':batch_index}),flush=True)
                accum_metrics={k:0. for k in accum_metrics};accum_count=0
                continue
            scheduler.step();state['update']+=1
            if rank==0 and (state['update']%a.log_every==0 or state['update']<=3):
                now=time.time();record={'event':'train','update':state['update'],'epoch':epoch+1,'micro_batch_index':batch_index+1,'sigma':sigma,'lr_encoder':scheduler.get_last_lr()[0],'lr_head':scheduler.get_last_lr()[1],'grad_norm':float(norm),'grad_scale':scaler.get_scale(),'elapsed_s':now-start,'cuda_peak_GiB':torch.cuda.max_memory_allocated(device)/2**30,**{k:v/accum_count for k,v in accum_metrics.items()}}
                elapsed=now-last_log;record.update({'sequence_length':int(b['input_ids'].shape[1]),'context_limit':a.max_len,'seconds_per_update':elapsed/(state['update']-last_logged_update),'questions_per_second':(state['update']-last_logged_update)*config['effective_batch']/elapsed,'amp_skipped_updates_since_resume':skipped_updates,'cuda_reserved_GiB':torch.cuda.memory_reserved(device)/2**30,'cuda_free_GiB':torch.cuda.mem_get_info(device)[0]/2**30})
                logger.write(json.dumps(record,allow_nan=False)+'\n');logger.flush();print(json.dumps(record),flush=True);last_log=now;last_logged_update=state['update']
                if state['update']%100==0:update_monitor()
            accum_metrics={k:0. for k in accum_metrics};accum_count=0
            evaluated=False;is_best=False
            if a.eval_every and state['update']%a.eval_every==0:
                metrics,_=evaluate('validation');evaluated=True
                is_best=metrics['nll']<state['best_nll']
                if is_best:state['best_nll']=metrics['nll']
            if (a.save_every and state['update']%a.save_every==0) or is_best:checkpoint(is_best)
            if a.max_updates and state['update']>=a.max_updates:stopped=True;break
        state['epoch']=epoch+1 if not stopped else epoch;state['next_batch']=0 if not stopped else state['next_batch']
        if not stopped:state['epoch_question_offset']=0
        metrics,_=evaluate('validation');is_best=metrics['nll']<state['best_nll']
        if is_best:state['best_nll']=metrics['nll']
        checkpoint(is_best)
        if stopped:break
    if not a.smoke:
        # All ranks evaluate the selected checkpoint, never select it by test performance.
        best=state['best_checkpoint']
        if world>1:
            value=[best];dist.broadcast_object_list(value,src=0);best=value[0]
        model.load_state_dict(load_file(str(Path(best)/'model.safetensors')),strict=True)
        _,calibration=evaluate('calibration',save_predictions=True)
        temperatures=[1.,1.,1.]
        if rank==0:
            # Official fit_one_temp logic, on a separate chronological calibration split.
            for qt in range(3):
                selected=[r for r in calibration if r['qtype']==qt]
                if len(selected)<10:continue
                max_k=max(len(r['logits']) for r in selected)
                z=torch.full((len(selected),max_k),-1e4);target=torch.zeros_like(z)
                for i,r in enumerate(selected):z[i,:len(r['logits'])]=torch.tensor(r['logits']);target[i,r['label']]=1.
                logt=torch.zeros(1,requires_grad=True);opt=torch.optim.LBFGS([logt],lr=.1,max_iter=100)
                def closure():
                    opt.zero_grad();loss=-(target*torch.log_softmax(z/logt.exp(),-1)).sum(-1).mean();loss.backward();return loss
                opt.step(closure);temperatures[qt]=float(logt.exp().clamp(.1,10).detach())
            (out/'calibration.json').write_text(json.dumps({'temperature':temperatures,'source':'held-out calibration','selected_checkpoint':best},indent=2)+'\n')
            final=out/'final';final.mkdir(exist_ok=True)
            save_file({k:v.detach().half().cpu().contiguous() for k,v in model.state_dict().items()},str(final/'model.safetensors'))
            model.encoder.config.save_pretrained(final/'encoder');agent.tok.save_pretrained(final/'tokenizer')
            cfg=json.loads((Path(best)/'rl_agent_config.json').read_text());cfg['temperature']=temperatures;cfg['recommendation_training']['calibration_fitted']=True
            (final/'rl_agent_config.json').write_text(json.dumps(cfg,indent=2)+'\n')
            for schema_file in ('schema.json','questions.json'):
                if (Path(a.data)/schema_file).exists():shutil.copy2(Path(a.data)/schema_file,final/schema_file)
            if (Path(a.data)/'schema.json').exists():shutil.copy2(out/'data_manifest.json',final/'manifest.json')
        if world>1:
            values=[temperatures];dist.broadcast_object_list(values,src=0);temperatures=values[0]
        evaluate('test',save_predictions=True,stage='uncalibrated')
        evaluate('test',temperatures=temperatures,save_predictions=True,stage='calibrated')
    if rank==0:
        logger.close();(out/'FINISHED.json').write_text(json.dumps({'updates':state['update'],'best_checkpoint':state['best_checkpoint'],'smoke':a.smoke,'elapsed_s':time.time()-start},indent=2)+'\n')
    barrier()
    if world>1:dist.destroy_process_group()


if __name__=='__main__':main()
