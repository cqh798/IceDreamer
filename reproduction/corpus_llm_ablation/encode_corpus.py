"""Encode evidence cards and freeze train-only common-width representations."""
from pathlib import Path
import os
os.environ.setdefault('HF_HOME',str(Path(__file__).resolve().parents[2]/'.hf_text_cache'))
os.environ.setdefault('OPENBLAS_NUM_THREADS','8');os.environ.setdefault('OMP_NUM_THREADS','8')
import argparse,gc,hashlib,json,time
import numpy as np
import torch
from transformers import AutoModel,AutoTokenizer
from sklearn.decomposition import PCA
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent;C=OUT/'corpus'
SPECS={'qwen06':('Qwen3-Embedding-0.6B','last_token',16),'qwen4b':('Qwen3-Embedding-4B','last_token',1),'deepseek':('DeepSeek-R1-Distill-Qwen-1.5B','masked_mean',4)}
def dump(path,d):
 tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(d,indent=2,allow_nan=False));tmp.replace(path)
def encode(key):
 torch.set_num_threads(6);torch.backends.cuda.matmul.allow_tf32=False
 modelname,pooling,batch=SPECS[key];modelpath=ROOT/('models/'+modelname if key!='deepseek' else modelname)
 registry=json.loads((C/'text_registry.json').read_text());indices=json.loads((C/'text_indices.json').read_text())
 used=sorted(set(x for row in indices['full'] for x in row)) if key!='qwen06' else list(range(len(registry)))
 cache=OUT/'embeddings'/key;cache.mkdir(parents=True,exist_ok=True)
 fingerprint={'model':modelname,'registry_sha256':hashlib.sha256((C/'text_registry.json').read_bytes()).hexdigest(),'pooling':pooling,'precision':'float32','max_tokens':2048,'used_ids_sha256':hashlib.sha256(json.dumps(used).encode()).hexdigest()}
 if key!='deepseek':fingerprint['revision']=json.loads((OUT/(modelname+'_remote.json')).read_text())['sha']
 else:fingerprint['local_config_sha256']=hashlib.sha256((modelpath/'config.json').read_bytes()).hexdigest()
 progressfile=cache/'progress.json';start_index=0
 if progressfile.exists():
  old=json.loads(progressfile.read_text());assert old['fingerprint']==fingerprint,'Encoding source changed; use a new cache'
  start_index=old['encoded_count']
 tokenizer=AutoTokenizer.from_pretrained(modelpath,local_files_only=True,padding_side='left',trust_remote_code=False)
 lengths=[]
 for start in range(0,len(used),200):lengths.extend(len(v) for v in tokenizer([registry[i] for i in used[start:start+200]],truncation=False)['input_ids'])
 assert max(lengths)<=2048,('Text must not be silently truncated',max(lengths))
 print('TOKEN_LENGTH',key,min(lengths),max(lengths),'cards',len(used),flush=True)
 if start_index<len(used):
  model=AutoModel.from_pretrained(modelpath,local_files_only=True,torch_dtype=torch.float32,attn_implementation='sdpa',trust_remote_code=False).cuda().eval()
  dim=int(model.config.hidden_size)
  native=np.lib.format.open_memmap(cache/'native.npy',mode='r+' if start_index else 'w+',dtype=np.float32,shape=(len(registry),dim))
  started=time.monotonic()
  with torch.inference_mode():
   for start in range(start_index,len(used),batch):
    ids=used[start:start+batch];tok=tokenizer([registry[i] for i in ids],padding=True,truncation=False,return_tensors='pt').to('cuda')
    out=model(**tok,use_cache=False).last_hidden_state
    if pooling=='last_token':features=out[:,-1,:]
    else:
     mask=tok['attention_mask'].unsqueeze(-1).to(out.dtype);features=(out*mask).sum(1)/mask.sum(1)
    features=torch.nn.functional.normalize(features.float(),p=2,dim=-1)
    assert torch.isfinite(features).all();native[ids]=features.cpu().numpy()
    if start%max(batch*20,1)==0 or start+batch>=len(used):
     native.flush();d={'status':'encoding','fingerprint':fingerprint,'encoded_count':min(start+batch,len(used)),'total_count':len(used),'elapsed_seconds':time.monotonic()-started}
     dump(progressfile,d);print('ENCODE',key,d['encoded_count'],'/',len(used),flush=True)
  native.flush();del native,model;gc.collect();torch.cuda.empty_cache()
 native=np.load(cache/'native.npy',mmap_mode='r');fit_ids=np.array(indices['full'][:384],dtype=int).reshape(-1)
 fit=np.asarray(native[fit_ids],dtype=np.float32);assert np.isfinite(fit).all()
 projector=PCA(n_components=256,svd_solver='randomized',random_state=42);projector.fit(fit)
 np.savez(cache/'projection.npz',mean=projector.mean_,components=projector.components_,explained_variance_ratio=projector.explained_variance_ratio_)
 variants=list(indices) if key=='qwen06' else ['full']
 for variant in variants:
  ids=np.array(indices[variant],dtype=int);features=projector.transform(np.asarray(native[ids.reshape(-1)],dtype=np.float32)).reshape(528,8,256)
  common=np.zeros((528,8,1536),dtype=np.float32);common[:,:,:256]=features
  assert np.isfinite(common).all();np.save(cache/(variant+'.npy'),common)
 meta={**fingerprint,'status':'complete','cards_encoded':len(used),'native_dimension':native.shape[1],'shared_input_dimension':1536,'active_projection_dimension':256,'projection_fit':'full-corpus cards from months0..383 only; identical projector across content ablations','retained_training_variance':float(projector.explained_variance_ratio_.sum()),'token_length_min':min(lengths),'token_length_max':max(lengths),'truncated_cards':0,'variants':variants}
 dump(cache/'manifest.json',meta);dump(progressfile,{'status':'complete','fingerprint':fingerprint,'encoded_count':len(used),'total_count':len(used)})
 print('ENCODER_COMPLETE',key,json.dumps(meta),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--encoder',choices=SPECS,required=True);a=p.parse_args();encode(a.encoder)
