"""Fit the matched observation/semantic response objectives with the frozen predictor."""
from pathlib import Path
import argparse,json,random,time
import numpy as np
import torch
from torch.utils.data import DataLoader,RandomSampler
from train import MonthlyCards
from evaluation import evaluate
from response_model import make_model
WEIGHTS={'forecast':{'forecast':1.,'physical':0.,'latent':0.,'coefficient':0.},'observation':{'forecast':1.,'physical':.001,'latent':0.,'coefficient':0.},'consistency':{'forecast':1.,'physical':0.,'latent':.001,'coefficient':.01},'joint':{'forecast':1.,'physical':.001,'latent':.001,'coefficient':.01}}

def main():
 p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--objective',choices=WEIGHTS,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
 torch.set_num_threads(4);random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42);torch.backends.cuda.matmul.allow_tf32=False
 model=make_model(42).cuda();g=torch.Generator().manual_seed(42);view_rng=random.Random(42017)
 trainset=MonthlyCards(a.data,'train');validation=DataLoader(MonthlyCards(a.data,'val'),batch_size=1,shuffle=False,num_workers=2,pin_memory=True,persistent_workers=True)
 loader=DataLoader(trainset,batch_size=1,sampler=RandomSampler(trainset,generator=g),num_workers=4,pin_memory=True,persistent_workers=True,generator=torch.Generator().manual_seed(1042))
 mask=torch.from_numpy(np.load(a.data/'mask.npy')).cuda();clim=torch.from_numpy(np.load(a.data/'sic_climatology.npy')).cuda()
 optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.0001,weight_decay=.01);scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=12,eta_min=.00001)
 model.text.view='full';initial,_=evaluate(model,'icedreamer',validation,mask,clim,clip_negative=False);best=initial['MAE_percent'];bad=0
 config={'objective':a.objective,'loss_weights':WEIGHTS[a.objective],'seed':42,'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad)}
 assert config['trainable_parameters']==212437
 torch.save({'adapter':model.text.state_dict(),'epoch':0,'validation':initial,'config':config},a.output/'best.pt')
 for epoch in range(12):
  if bad>=4:break
  model.train();started=time.monotonic()
  for x,y,ids,_ in loader:
   x,y=x.cuda(non_blocking=True),y.cuda(non_blocking=True);draw=view_rng.random();model.text.view='full' if draw<.5 else ('paraphrase1' if draw<.75 else 'paraphrase2');alternate='paraphrase1' if model.text.view=='full' else 'full'
   optimizer.zero_grad(set_to_none=True);pred=model(x,ids);losses={'forecast':(pred[:,:,mask]-y[:,:,mask]).abs().mean()}
   if a.objective!='forecast':losses.update(model.text.auxiliary_losses(alternate))
   loss=sum(config['loss_weights'][k]*v for k,v in losses.items());assert torch.isfinite(loss)
   loss.backward();torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.);optimizer.step();model.text.last=None
  model.text.view='full';val,_=evaluate(model,'icedreamer',validation,mask,clim,clip_negative=False)
  if val['MAE_percent']<best:
   best,bad=val['MAE_percent'],0;torch.save({'adapter':model.text.state_dict(),'epoch':epoch+1,'validation':val,'config':config},a.output/'best.pt')
  else:bad+=1
  scheduler.step();print(json.dumps({'epoch':epoch+1,'validation_MAE':val['MAE_percent'],'best_MAE':best,'bad_epochs':bad,'seconds':time.monotonic()-started}),flush=True)
if __name__=='__main__':main()
