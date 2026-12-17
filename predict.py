"""Reproduce a four-month forecast from normalized numerical histories."""
import argparse
import numpy as np
import torch
from model import make_model
p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--output',required=True);p.add_argument('--checkpoint');p.add_argument('--device',default='cuda');a=p.parse_args()
torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False
packet=np.load(a.input);x=packet['x'];ids=packet['history_indices']
assert x.shape==(41,448,304) and ids.shape==(12,) and np.isfinite(x).all()
model=make_model(a.checkpoint).to(a.device).eval()
with torch.inference_mode():pred=model(torch.from_numpy(x)[None].to(a.device),torch.from_numpy(ids)[None].to(a.device)).clamp_min(0)[0].cpu().numpy()
np.savez_compressed(a.output,sic=pred)
print('Saved',pred.shape,a.output)
