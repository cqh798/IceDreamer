from pathlib import Path
import json
import numpy as np
import torch
EXP=Path(__file__).resolve().parent/"data"

def forward(model,name,x,text):
    return model(x,text) if name == 'icedreamer' else model(x)

class Scores:
    def __init__(self,mask):
        self.mask=mask
        self.npix=int(mask.sum())
        self.total=torch.zeros(7,4,device='cuda',dtype=torch.float64)
        self.samples=0
        self.per_sample=[]

    def add(self,pred,y,clim,t):
        p=pred.float()[:,:,self.mask]
        o=y.float()[:,:,self.mask]
        c=clim.float()[:,:,self.mask]
        err=(p-o).double()
        a=(p-c).double()
        b=(o-c).double()
        ae=err.abs().sum(-1)
        se=err.square().sum(-1)
        extent=((p>=.15)!=(o>=.15)).sum(-1).double()
        parts=(ae.sum(0),se.sum(0),extent.sum(0),(a*b).sum((0,2)),a.square().sum((0,2)),b.square().sum((0,2)),torch.ones_like(ae).sum(0)*self.npix)
        self.total += torch.stack(parts)
        self.samples+=len(y)
        self.per_sample.extend({'first_target_index':int(tt), 'mae':aa.tolist(),'mse':ss.tolist(),'iiee_million_km2':ii.tolist()} for tt,aa,ss,ii in zip(t.tolist(),(ae/self.npix).cpu(),(se/self.npix).cpu(),(extent*.000625).cpu()))

    def result(self):
        ae,se,extent,ab,aa,bb,n=self.total.cpu().numpy()
        acc=ab/np.sqrt(aa*bb).clip(1e-30)
        lead={'MAE_percent':(ae/n*100).tolist(),'RMSE_percent':(np.sqrt(se/n)*100).tolist(),'IIEE_million_km2':(extent/self.samples*.000625).tolist(),'ACC_percent':(acc*100).tolist()}
        return {'samples':self.samples,'ocean_pixels':self.npix,'MAE_percent':float(ae.sum()/n.sum()*100),'RMSE_percent':float(np.sqrt(se.sum()/n.sum())*100),'IIEE_million_km2':float(extent.sum()/(self.samples*4)*.000625),'ACC_percent':float(ab.sum()/np.sqrt(aa.sum()*bb.sum()).clip(1e-30)*100),'by_lead':lead}

@torch.no_grad()
def evaluate(model,name,loader,mask,climatology,limit=0,clip_negative=True):
    if model is not None:
        model.eval()
    scores=Scores(mask)
    for i,(x,y,text,t) in enumerate(loader):
        if limit and i>=limit: break
        x,y=x.cuda(non_blocking=True),y.cuda(non_blocking=True)
        months=(t[:,None]+torch.arange(4)[None,:])%12
        clim=climatology[months.cuda()]
        if name=='persistence':
            history=json.loads((EXP/'time_dict.json').read_text())['sic']
            pred=x[:,history-1:history].expand(-1,4,-1,-1)
        elif name=='climatology':
            pred=clim
        else:
            pred=forward(model,name,x,text)
        assert pred.shape==y.shape and torch.isfinite(pred).all(), 'Invalid predictions'
        # Match repository test convention: set negatives to zero, no upper clipping.
        pred=pred.clamp_min(0) if clip_negative else pred
        scores.add(pred,y,clim,t)
    return scores.result(), scores.per_sample
