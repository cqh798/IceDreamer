"""Exact original numerical windows, with explicit causal evidence indices."""
from pathlib import Path
import json
import numpy as np
import torch
from torch.utils.data import Dataset
DATA=Path(__file__).resolve().parents[1]/'lead4_comparison'
class EvidenceDataset(Dataset):
    def __init__(self,split):
        self.times=json.loads((DATA/'time_dict.json').read_text())
        self.start,self.stop={'train':(0,384),'val':(384,432),'test':(432,528)}[split]
        self.variables={v:np.load(DATA/'data'/(v+'.npy'),mmap_mode='r') for v in self.times}
    def __len__(self):return self.stop-self.start-12-4+1
    def __getitem__(self,index):
        t=self.start+index+12
        x=np.concatenate([self.variables[v][t-h:t] for v,h in self.times.items()],axis=0)
        y=np.array(self.variables['sic'][t:t+4],copy=True)
        indices=torch.arange(t-12,t,dtype=torch.long)
        return torch.from_numpy(x),torch.from_numpy(y),indices,t
