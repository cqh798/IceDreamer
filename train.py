"""Train the published predictor from scratch on preprocessed numerical arrays."""
from pathlib import Path
import argparse,csv,json,random,time
import numpy as np
import torch
from torch.utils.data import Dataset,DataLoader,RandomSampler
from model import make_model,ROOT
from evaluation import evaluate

class MonthlyCards(Dataset):
 def __init__(self,data,split):
  self.start,self.stop={'train':(0,384),'val':(384,432),'test':(432,528)}[split]
  self.times=json.loads((ROOT/'data/time_dict.json').read_text())
  self.arrays={v:np.load(data/f'{v}.npy',mmap_mode='r') for v in self.times}
 def __len__(self):return self.stop-self.start-15
 def __getitem__(self,index):
  origin=self.start+index+12
  x=np.concatenate([self.arrays[v][origin-h:origin] for v,h in self.times.items()])
  y=np.array(self.arrays['sic'][origin:origin+4],copy=True)
  return torch.from_numpy(x),torch.from_numpy(y),torch.arange(origin-12,origin),origin

def main():
 p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--seed',type=int,default=42);p.add_argument('--representation',choices=['text','numeric'],default='text');a=p.parse_args()
 a.output.mkdir(parents=True,exist_ok=True)
 torch.set_num_threads(4);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed);torch.cuda.manual_seed_all(a.seed);torch.backends.cuda.matmul.allow_tf32=False
 features=None if a.representation=='text' else ROOT/'data/numeric_control_1536.npy'
 model=make_model(load_weights=False,feature_cache=features).cuda()
 loaders=[];generators=[]
 for j,(split,workers) in enumerate([('train',4),('val',2)]):
  g=torch.Generator().manual_seed(a.seed);torch.empty((),dtype=torch.int64).random_(generator=g);generators.append(g)
  loaders.append(DataLoader(MonthlyCards(a.data,split),batch_size=1,sampler=RandomSampler(MonthlyCards(a.data,split),generator=g),num_workers=workers,pin_memory=True,persistent_workers=True,generator=torch.Generator().manual_seed(a.seed+1000+j)))
 mask=torch.from_numpy(np.load(a.data/'mask.npy')).cuda();clim=torch.from_numpy(np.load(a.data/'sic_climatology.npy')).cuda()
 optimizer=torch.optim.Adam(model.parameters(),lr=.001);scheduler=torch.optim.lr_scheduler.StepLR(optimizer,step_size=10,gamma=.5)
 first,bad,best=0,0,float('inf')
 if (a.output/'last.pt').exists():
  state=torch.load(a.output/'last.pt',map_location='cpu',weights_only=False);model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer']);scheduler.load_state_dict(state['scheduler']);first,bad,best=state['epoch'],state['bad'],state['best']
  random.setstate(state['python_rng']);np.random.set_state(state['numpy_rng']);torch.set_rng_state(state['torch_rng']);torch.cuda.set_rng_state_all(state['cuda_rng'])
  for g,value in zip(generators,state['sampler_rng']):g.set_state(value)
 for epoch in range(first,100):
  if bad>=10:break
  model.train();started=time.monotonic()
  for x,y,ids,_ in loaders[0]:
   x,y=x.cuda(non_blocking=True),y.cuda(non_blocking=True);optimizer.zero_grad(set_to_none=True)
   pred=model(x,ids);loss=(pred[:,:,mask]-y[:,:,mask]).abs().mean();assert torch.isfinite(loss)
   loss.backward();optimizer.step()
  val,_=evaluate(model,'icedreamer',loaders[1],mask,clim,clip_negative=False)
  criterion=val['MAE_percent']/100
  if criterion<best:
   best,bad=criterion,0;torch.save({'model':model.state_dict(),'seed':a.seed,'epoch':epoch+1,'validation':val},a.output/'best.pt')
  else:bad+=1
  scheduler.step();torch.save({'model':model.state_dict(),'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),'epoch':epoch+1,'bad':bad,'best':best,'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all(),'sampler_rng':[g.get_state() for g in generators]},a.output/'last.pt')
  print(json.dumps({'epoch':epoch+1,'validation_MAE':val['MAE_percent'],'best_MAE':best*100,'bad_epochs':bad,'seconds':time.monotonic()-started}),flush=True)
if __name__=='__main__':main()
