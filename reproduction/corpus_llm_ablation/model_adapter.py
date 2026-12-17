"""Evidence-card conditioning; original IceMamba and IceDreamer sources are unchanged."""
from pathlib import Path
import sys, types
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[2]
EXP=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'experiments/lead4_comparison'))
sys.path.insert(0,str(ROOT/'IceDreamer-main'))
from Model.IceDreamer.IceDreamerV3 import IceDreamerV3
from Model.IceDreamer.IceDreamerV2 import SpatialDreamGenerator, SSMODE

class EvidenceConditioner(nn.Module):
    def __init__(self, original, cache, routing='regional', enabled=True):
        super().__init__()
        # Transfer the existing initialized layers, without drawing new random weights.
        self.encode=original.encode
        self.temporal_position=original.temporal_position
        self.score=original.score
        self.film=original.film
        self.history=original.history
        self.routing=routing;self.enabled=enabled
        features=np.load(cache)
        assert features.shape==(528,8,1536) and np.isfinite(features).all()
        self.register_buffer('embeddings',torch.from_numpy(features.copy()),persistent=False)
        weights=np.load(EXP/'corpus/routing_weights.npy')
        assert weights.shape==(7,448,304)
        self.register_buffer('routing_weights',torch.from_numpy(weights.copy()),persistent=False)

    def forward(self,x,indices):
        if not self.enabled:return x
        indices=indices.to(device=x.device,dtype=torch.long)
        assert indices.shape==(x.shape[0],self.history)
        encoded=self.encode(self.embeddings[indices])+self.temporal_position.unsqueeze(2)
        context=(encoded*self.score(encoded).softmax(dim=1)).sum(dim=1)
        logits=self.film(context)
        global_logits=logits[:,0,:,None,None]
        residual=logits[:,1:]-logits[:,0:1]
        if self.routing=='regional':
            field=torch.einsum('bkc,khw->bchw',residual,self.routing_weights)
        elif self.routing=='uniform':
            field=residual.mean(1)[:,:,None,None]*self.routing_weights.sum(0)[None,None]
        else:raise ValueError(self.routing)
        scale,shift=(global_logits+.5*field).chunk(2,dim=1)
        return x*(1+.1*scale.tanh())+.1*shift.tanh()

def context_forward(self,x):
    if self.context_mode=='none':return torch.zeros_like(x)
    if self.context_mode=='local':return self.scale*self.local(x)
    b,_,h,w=x.shape
    ph,pw=min(h,self.pool_size),min(w,self.pool_size)
    context=self.reduce(F.adaptive_avg_pool2d(x,(ph,pw)))
    context=context+self.position(context)
    tokens=context.flatten(2).transpose(1,2)
    qkv=self.qkv(self.norm1(tokens)).reshape(b,ph*pw,3,4,self.hidden//4)
    q,k,v=qkv.permute(2,0,3,1,4).unbind(0)
    attn=F.scaled_dot_product_attention(q,k,v,dropout_p=0.)
    attn=attn.transpose(1,2).reshape(b,ph*pw,self.hidden)
    tokens=tokens+self.proj(attn)
    tokens=tokens+self.ffn(self.norm2(tokens))
    context=tokens.transpose(1,2).reshape(b,self.hidden,ph,pw)
    context=self.expand(context)
    return self.scale*F.interpolate(context,size=(h,w),mode='bilinear',align_corners=False)

ARMS={
 'full':dict(encoder='qwen06',corpus='full'),
 'no_text':dict(encoder='qwen06',corpus='full',enabled=False),
 **{v:dict(encoder='qwen06',corpus=v) for v in ['without_calendar','without_process','without_regions','without_tendency','repaired_global','stale_12m']},
 'numeric_control':dict(encoder='numeric',corpus='full'),
 'uniform_routing':dict(encoder='qwen06',corpus='full',routing='uniform'),
 'no_spatial_context':dict(encoder='qwen06',corpus='full',context='none'),
 'local_context_only':dict(encoder='qwen06',corpus='full',context='local'),
 'global_context_only':dict(encoder='qwen06',corpus='full',context='global'),
 'full_deepseek':dict(encoder='deepseek',corpus='full'),
 'full_qwen4b':dict(encoder='qwen4b',corpus='full')}

def cache_path(arm):
    spec=ARMS[arm]
    return EXP/'corpus/numeric_control_1536.npy' if spec['encoder']=='numeric' else EXP/'embeddings'/spec['encoder']/(spec['corpus']+'.npy')

def make_model(arm):
    assert SSMODE=='sscore','Native selective-scan CUDA extension required'
    spec=ARMS[arm]
    model=IceDreamerV3(in_chans=41,num_forecast=4,sic_history=12,forecast_head='direct',
        patchembed_version='v1',downsample_version='v1',use_checkpoint=True)
    model.text=EvidenceConditioner(model.text,cache_path(arm),spec.get('routing','regional'),spec.get('enabled',True))
    if spec.get('context'):
        for module in model.modules():
            if isinstance(module,SpatialDreamGenerator):
                module.context_mode=spec['context']
                module.forward=types.MethodType(context_forward,module)
    return model
