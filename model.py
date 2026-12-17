"""DPSI-conditioned IceDreamer, with uniform regional aggregation."""
from pathlib import Path
import numpy as np
import torch
from torch import nn
import sys
ROOT=Path(__file__).resolve().parent
try:
 import selective_scan_cuda_core
except ImportError:
 sys.path.insert(0,str(ROOT/'native/prebuilt'))
 try:import selective_scan_cuda_core
 except ImportError:pass
from Model.IceDreamer.IceDreamerV3 import IceDreamerV3
from Model.IceDreamer.IceDreamerV2 import SSMODE

class RegionalConditioner(nn.Module):
 def __init__(self,initial,feature_cache=None):
  super().__init__()
  self.encode=initial.encode;self.temporal_position=initial.temporal_position
  self.score=initial.score;self.film=initial.film;self.history=initial.history
  self.register_buffer('embeddings',torch.from_numpy(np.load(feature_cache or ROOT/'data/card_features.npy').copy()),persistent=False)
  self.register_buffer('routing_weights',torch.from_numpy(np.load(ROOT/'data/routing_weights.npy').copy()),persistent=False)
 def forward(self,x,indices):
  indices=indices.to(device=x.device,dtype=torch.long)
  encoded=self.encode(self.embeddings[indices])+self.temporal_position.unsqueeze(2)
  context=(encoded*self.score(encoded).softmax(1)).sum(1)
  logits=self.film(context);global_logits=logits[:,0,:,None,None]
  regional=(logits[:,1:]-logits[:,0:1]).mean(1)[:,:,None,None]
  field=regional*self.routing_weights.sum(0)[None,None]
  scale,shift=(global_logits+.5*field).chunk(2,dim=1)
  return x*(1+.1*scale.tanh())+.1*shift.tanh()

def make_model(checkpoint=None,load_weights=True,feature_cache=None):
 assert SSMODE=='sscore','Install the native selective-scan extension from native/selective_scan for this environment.'
 model=IceDreamerV3(in_chans=41,num_forecast=4,sic_history=12,forecast_head='direct',patchembed_version='v1',downsample_version='v1',use_checkpoint=True)
 model.text=RegionalConditioner(model.text,feature_cache)
 if load_weights:
  state=torch.load(checkpoint or ROOT/'checkpoints/IceDreamer_seed42.pt',map_location='cpu',weights_only=True)
  model.load_state_dict(state['model'],strict=True)
 return model
