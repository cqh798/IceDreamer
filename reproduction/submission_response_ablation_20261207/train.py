"""Matched residual adapters, learned from the original train/validation split."""
import argparse
import csv
import math
import random
import sys
import time
import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler
from common import ROOT, OUT, BASE, ARMS, LOSS_WEIGHTS, read, dump, source_hashes, sha
from repair_model import make_model
sys.path.insert(0, str(ROOT / 'experiments/corpus_llm_ablation'))
sys.path.insert(0, str(BASE))
from dataset import EvidenceDataset
from train_compare import evaluate, seed_all


def save(path, value):
    tmp = path.with_suffix('.tmp')
    torch.save(value, tmp)
    tmp.replace(path)


def setup():
    torch.set_num_threads(4)
    seed_all(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    return make_model(42).cuda()


def train(arm):
    run = OUT / 'runs' / arm
    run.mkdir(parents=True, exist_ok=True)
    if (run / 'TRAINING_DONE.json').exists():
        return
    model = setup()
    hashes = source_hashes()
    config = dict(arm=arm, seed=42, source_hashes=hashes,
        embedding_manifest=read(OUT / 'embeddings/manifest.json'),
        total_parameters=sum(p.numel() for p in model.parameters()),
        trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        numerical_backbone_frozen=True, pretrained_original_conditioner_frozen=True,
        parameters_identical_across_arms=True, parent_study='semantic_response_repair_20261204', max_epochs=12, patience=4,
        optimizer='AdamW', lr=.0001, weight_decay=.01, batch_size=1,
        checkpoint_selection='validation masked MAE, including epoch0 unchanged original prediction',
        train_samples=369, validation_samples=33, test_samples=81,
        loss_weights=LOSS_WEIGHTS[arm],
        augmentation='same 50% full and 25% each joint-paraphrase1/2 data order in both arms',
        physical_targets='actual historical heat, air-temperature and SST standardized anomalies; no future or forecast sign labels',
        initialization='frozen seed42 main predictor; exact zero residual correction')
    if (run / 'config.json').exists():
        assert read(run / 'config.json') == config
    else:
        dump(run / 'config.json', config)
    mask = torch.from_numpy(np.load(BASE / 'data/mask.npy')).cuda()
    clim = torch.from_numpy(np.load(BASE / 'data/sic_climatology.npy')).cuda()
    generator = torch.Generator().manual_seed(42)
    dataset = EvidenceDataset('train')
    loader = DataLoader(dataset, batch_size=1, sampler=RandomSampler(dataset, generator=generator),
                        num_workers=4, pin_memory=True, persistent_workers=True,
                        generator=torch.Generator().manual_seed(1042))
    validation = DataLoader(EvidenceDataset('val'), batch_size=1, shuffle=False,
                            num_workers=2, pin_memory=True, persistent_workers=True)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=.0001, weight_decay=.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=12, eta_min=.00001)
    # Separate RNGs prevent auxiliary computations from changing text views/order.
    view_rng = random.Random(42017)
    first, bad, elapsed = 0, 0, 0.
    if (run / 'last.pt').exists():
        state = torch.load(run / 'last.pt', map_location='cpu')
        model.text.load_state_dict(state['adapter'])
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        first, bad, best, elapsed = state['epoch'], state['bad'], state['best'], state['elapsed']
        generator.set_state(state['sampler_rng'])
        view_rng.setstate(state['view_rng'])
        torch.set_rng_state(state['torch_rng'])
        torch.cuda.set_rng_state_all(state['cuda_rng'])
    else:
        model.text.view='full'
        initial, _ = evaluate(model, 'icedreamer', validation, mask, clim, clip_negative=False)
        best = initial['MAE_percent']
        save(run / 'best.pt', dict(adapter=model.text.state_dict(), epoch=0, validation=initial, config=config))
        dump(run / 'initial_validation.json', initial)
    started = time.monotonic()
    for epoch in range(first, 12):
        if bad >= 4:
            break
        epoch_started=time.monotonic()
        model.train()
        totals=dict(forecast=0., physical=0., latent=0., coefficient=0.)
        for step,(x,y,indices,origin) in enumerate(loader):
            x,y=x.cuda(non_blocking=True),y.cuda(non_blocking=True)
            draw=view_rng.random()
            model.text.view='full' if draw<.5 else ('paraphrase1' if draw<.75 else 'paraphrase2')
            alternate='paraphrase1' if model.text.view=='full' else 'full'
            optimizer.zero_grad(set_to_none=True)
            prediction=model(x,indices)
            forecast=(prediction[:,:,mask]-y[:,:,mask]).abs().mean()
            losses={'forecast':forecast}
            if any(config['loss_weights'][k] for k in ['physical','latent','coefficient']):
                losses.update(model.text.auxiliary_losses(alternate))
            loss=sum(config['loss_weights'][key]*value for key,value in losses.items())
            assert torch.isfinite(loss)
            loss.backward()
            gradients=[p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
            assert gradients and all(torch.isfinite(g).all() for g in gradients)
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.)
            optimizer.step()
            model.text.last=None
            for key,value in losses.items():
                totals[key]+=float(value.detach())
            if step%50==0:
                state=dict(status='training',arm=arm,epoch=epoch+1,step=step+1,
                    steps_per_epoch=369,forecast_mae=totals['forecast']/(step+1),
                    elapsed_seconds=elapsed+time.monotonic()-started)
                dump(run/'status.json',state)
                print('STEP',state,flush=True)
        model.text.view='full'
        metric,_=evaluate(model,'icedreamer',validation,mask,clim,clip_negative=False)
        if metric['MAE_percent']<best:
            best=metric['MAE_percent'];bad=0
            save(run/'best.pt',dict(adapter=model.text.state_dict(),epoch=epoch+1,validation=metric,config=config))
        else:
            bad+=1
        scheduler.step()
        row=dict(epoch=epoch+1,**{key:value/len(loader) for key,value in totals.items()},
                 val_MAE_pp=metric['MAE_percent'],best_val_MAE_pp=best,bad_epochs=bad,
                 seconds=time.monotonic()-epoch_started)
        history=run/'history.csv';exists=history.exists()
        with history.open('a',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(row))
            if not exists:writer.writeheader()
            writer.writerow(row)
        save(run/'last.pt',dict(adapter=model.text.state_dict(),optimizer=optimizer.state_dict(),
            scheduler=scheduler.state_dict(),epoch=epoch+1,best=best,bad=bad,
            elapsed=elapsed+time.monotonic()-started,sampler_rng=generator.get_state(),
            view_rng=view_rng.getstate(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()))
        dump(run/'status.json',dict(status='training',arm=arm,**row))
        print('EPOCH',row,flush=True)
    best_state=torch.load(run/'best.pt',map_location='cpu')
    model.text.load_state_dict(best_state['adapter']);model.eval();model.text.view='full'
    fields=[]
    with torch.inference_mode():
        for _,_,indices,_ in validation:
            indices=indices.cuda()
            _,g,r=model.text.represent(model.text.original.embeddings[indices])
            fields.append((g+.5*r).cpu())
    z=torch.cat(fields)
    dump(run/'conditioner_statistics.json',dict(
        selected_epoch=best_state['epoch'],additional_branch_saturation_fraction=float((z.tanh().abs()>.99).float().mean()),
        additional_branch_mean_tanh_slope=float((1-z.tanh().square()).mean()),
        additional_branch_logit_RMS=float(z.square().mean().sqrt()),
        measured_on='all33 validation histories, inside the Arctic routing support'))
    assert hashes==source_hashes(),'Repair sources changed during training'
    dump(run/'TRAINING_DONE.json',dict(status='complete',arm=arm,best_epoch=best_state['epoch'],
         validation=best_state['validation'],elapsed_seconds=elapsed+time.monotonic()-started))
    dump(run/'status.json',read(run/'TRAINING_DONE.json'))


def test(arm):
    run=OUT/'runs'/arm
    if (run/'test_metrics.json').exists():return
    model=setup()
    state=torch.load(run/'best.pt',map_location='cpu')
    assert state['config']['source_hashes']==source_hashes()
    model.text.load_state_dict(state['adapter']);model.text.view='full'
    mask=torch.from_numpy(np.load(BASE/'data/mask.npy')).cuda()
    clim=torch.from_numpy(np.load(BASE/'data/sic_climatology.npy')).cuda()
    loader=DataLoader(EvidenceDataset('test'),batch_size=1,shuffle=False,num_workers=2,pin_memory=True)
    metrics,samples=evaluate(model,'icedreamer',loader,mask,clim)
    metrics.update(arm=arm,seed=42,best_epoch=state['epoch'])
    dump(run/'test_metrics.json',metrics);dump(run/'test_per_sample.json',samples)
    print('REPAIR_TEST_COMPLETE',arm,metrics,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['train','test']);p.add_argument('--arm',choices=ARMS,required=True)
    args=p.parse_args();globals()[args.mode](args.arm)
