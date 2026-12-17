"""Frozen-model response confirmation over the full original evaluation period."""
from pathlib import Path
import argparse
import csv
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
DEST=Path(__file__).resolve().parent
PREVIOUS=ROOT/'experiments/submission_response_ablation_20261207'
sys.path.insert(0,str(PREVIOUS))
from common import BASE,GROUND,FULL,WEIGHTS,read,dump,sha,source_hashes

ARMS=['original','residual_augmented','residual_observation','residual_consistency','residual_grounded']
NEW_ARMS=['residual_observation','residual_consistency']
PROCESSES=['ocean_memory','surface_warming']
EDITS=['delete','redact','heldout_removal','paraphrase1','paraphrase2','paraphrase3','heldout_paraphrase']
REGIONS=['arctic','sector_300','sector_0','sector_60','sector_120','sector_180','sector_240','central']
PRIOR=[453,454,484,485,497,501,508,509]
ORIGINS={'val':list(range(396,429)),'test':list(range(444,525))}


def status(**data):
    dump(DEST/'status.json',dict(pid=os.getpid(),updated_unix=time.time(),**data))


def register():
    protocol=dict(version=1,seed=42,arms=ARMS,trainable_parameters_updated=False,
        scientific_question='Does improved response stability and paired observed error extend across the full original evaluation period?',
        validation_origins=ORIGINS['val'],test_origins=ORIGINS['test'],prior_case_origins=PRIOR,
        additional_origins=[o for o in ORIGINS['test'] if o not in PRIOR],
        checkpoint_policy='new loss arms use validation-selected checkpoints; original, forecast-only and full-loss reference arrays are reused byte for byte',
        intervention='all historical source cards, one process at a time; the previous7 cue-level views, with heldout removal/paraphrase never used for fitting',
        primary_scope='observed initial MIZ0.15--0.80; minimum32 ocean cells; seven disjoint output regions; local process active at least once in12-month input',
        secondary_scope='complete regional ocean',
        calibration='per-arm process/scope/region/lead validation0.95 quantile of the maximum absolute response of reference paraphrases1--3; require8 eligible validation origins; threshold max(validation reference,current-origin reference)',
        confirmatory_views=['heldout_removal','heldout_paraphrase'],
        physical_context='warm regime if initialized upper300 heat z>0.5 for ocean_memory, or both air and SST z>0.5 for surface_warming; future observations used only for response alignment/error evaluation',
        analysis='report full81 and additional73 origins separately; ratios count process-region-lead queries, not independent events; paired initialization-year block bootstrap differences',
        earlier_period_exposure='Original forecasting benchmark and8 case responses are already known; this is a frozen-model full-period confirmation, not a new unseen forecasting dataset.',
        predictor_sources=source_hashes(),study_source_sha256=sha(__file__),
        existing_GPU_jobs_interrupted=False,manuscripts_changed=False)
    path=DEST/'protocol.json'
    if path.exists():assert read(path)==protocol
    else:dump(path,protocol)
    return protocol


def measure(arm,smoke=False):
    import torch
    from repair_model import make_model
    torch.set_num_threads(4);torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=False
    model=make_model(42).cuda().eval()
    if arm!='original':
        state=torch.load(PREVIOUS/'runs'/arm/'best.pt',map_location='cpu')
        assert state['config']['source_hashes']==source_hashes()
        model.text.load_state_dict(state['adapter']);del state
    masks=np.load(ROOT/'paper/jstars_v3/corpus/region_masks.npy').astype(bool)&np.load(BASE/'data/mask.npy').astype(bool)
    assert np.max(masks[1:].sum(0))<=1,'Output regions must be geographically disjoint'
    times=read(BASE/'time_dict.json')
    variables={v:np.load(BASE/f'data/{v}.npy',mmap_mode='r') for v in times}
    activation=np.load(GROUND/'process_activations.npy')
    rules=read(GROUND/'protocol.json')['rules']
    banks={p+'__'+e:torch.from_numpy(np.load(GROUND/f'embeddings/{p}__{e}.npy')).cuda() for p in PROCESSES for e in EDITS}
    started=time.monotonic();completed=0
    selected_origins={'val':ORIGINS['val'][:1]} if smoke else ORIGINS
    runroot=DEST/('smoke' if smoke else 'runs')
    for split,origins in selected_origins.items():
        output=runroot/arm/split;output.mkdir(parents=True,exist_ok=True)
        for origin in origins:
            path=output/f'{origin}.npz'
            if path.exists():completed+=1;continue
            initial=np.asarray(variables['sic'][origin-1])
            scopes=np.stack([masks&(initial>=.15)&(initial<=.8),masks])
            cells=scopes.sum((-1,-2));weights=torch.from_numpy(scopes.astype('f8')/np.maximum(cells,1)[...,None,None]).cuda()
            observed=torch.from_numpy(np.array(variables['sic'][origin:origin+4],dtype='f8')).cuda()
            cached=PREVIOUS/'physical'/arm/str(origin)/'forecast_fields.npz'
            cached_fields=np.load(cached) if cached.exists() else None
            indices=torch.arange(origin-12,origin,device='cuda')[None]
            if cached_fields is None:
                x=torch.from_numpy(np.concatenate([variables[v][origin-h:origin] for v,h in times.items()]).copy())[None].cuda()
                model.text.feature_override=None
                with torch.inference_mode():original=model(x,indices).clamp_min(0)[0]
            else:original=torch.from_numpy(cached_fields['original']).cuda()
            original64=original.double()
            baseline_error=torch.einsum('lhw,srhw->srl',(original64-observed).abs(),weights)*100
            response=np.full((2,7,2,8,4),np.nan,dtype='f8')
            rms=np.full_like(response,np.nan);error_gain=np.full_like(response,np.nan)
            valid=np.broadcast_to(cells[...,None]>0,(2,8,4))
            for pi,process in enumerate(PROCESSES):
                for ei,edit in enumerate(EDITS):
                    if cached_fields is None:
                        model.text.feature_override=banks[process+'__'+edit]
                        with torch.inference_mode():edited=model(x,indices).clamp_min(0)[0]
                    else:edited=torch.from_numpy(cached_fields[process+'__all_sources__'+edit]).cuda()
                    delta=original64-edited.double()
                    signed=torch.einsum('lhw,srhw->srl',delta,weights)*100
                    rootmean=torch.einsum('lhw,srhw->srl',delta.square(),weights).clamp_min(0).sqrt()*100
                    gain=torch.einsum('lhw,srhw->srl',(edited.double()-observed).abs()-(original64-observed).abs(),weights)*100
                    for dest,values in [(response,signed),(rms,rootmean),(error_gain,gain)]:
                        values=values.cpu().numpy();values[~valid]=np.nan;dest[pi,ei]=values
            model.text.feature_override=None
            if smoke:
                # Verify reductions independently with NumPy on the actual fields.
                delta_np=(original.double()-edited.double()).cpu().numpy()*100
                sample_mask=scopes[0,4]
                if sample_mask.any():
                    assert np.allclose(response[-1,-1,0,4],delta_np[:,sample_mask].mean(1),atol=1e-10,rtol=1e-8)
                assert np.isfinite(response[:,:,valid]).all()
            local_active=np.stack([activation[origin-12:origin,:,rules.index(p)].any(0) for p in PROCESSES])
            tmp=path.with_suffix('.tmp')
            with tmp.open('wb') as f:
                np.savez_compressed(f,response=response,rms=rms,error_gain=error_gain,cells=cells,
                    baseline_MAE_pp=baseline_error.cpu().numpy(),local_active=local_active)
            tmp.replace(path)
            if cached_fields is not None:cached_fields.close()
            completed+=1
            if completed%5==0:
                status(status='running',arm=arm,split=split,origin=origin,completed_origins=completed,total_origins=114,
                    elapsed_seconds=time.monotonic()-started)
                print('CONFIRMATION',arm,completed,'/114',round(time.monotonic()-started,1),flush=True)
    dump(runroot/arm/'DONE.json',dict(status='complete',origins=completed,elapsed_seconds=time.monotonic()-started))
    if smoke:dump(DEST/'smoke_qa.json',dict(status='pass',arm=arm,origin=396,actual_response_shape=list(response.shape),
        numpy_reduction_matches=True,full_resolution=True,forecaster_refitted=False))


def summarize():
    records=[json.loads(line) for line in (ROOT/'experiments/corpus_llm_ablation/corpus/DPSI_evidence.jsonl').open()]
    all_rows=[];calibrations={}
    for arm in ARMS:
        validation=[dict(np.load(DEST/'runs'/arm/'val'/f'{o}.npz')) for o in ORIGINS['val']]
        reference=np.stack([np.abs(d['response'][:,3:6]).max(1) for d in validation])
        # [origin, process, scope, region, lead]
        eligible=np.stack([(d['cells'][None,:,:,None]>=32)&d['local_active'][:,None,:,None] for d in validation])
        threshold=np.full((2,2,8,4),np.nan)
        counts=np.zeros((2,2,8,4),dtype=int)
        for pi in range(2):
            for scope in range(2):
                for region in range(8):
                    for h in range(4):
                        values=reference[:,pi,scope,region,h]
                        ok=eligible[:,pi,scope,region,0]&np.isfinite(values)
                        counts[pi,scope,region,h]=int(ok.sum())
                        if ok.sum()>=8:threshold[pi,scope,region,h]=np.quantile(values[ok],.95)
        np.savez_compressed(DEST/f'calibration_{arm}.npz',threshold=threshold,eligible_validation_count=counts)
        calibrations[arm]=dict(calibrated_queries=int(np.isfinite(threshold).sum()),total_queries=128)
        for origin in ORIGINS['test']:
            d=dict(np.load(DEST/'runs'/arm/'test'/f'{origin}.npz'))
            for pi,process in enumerate(PROCESSES):
                for ri,region in enumerate(REGIONS[1:],1):
                    # Primary analyses use seven geographically disjoint regions.
                    if not d['local_active'][pi,ri] or d['cells'][0,ri]<32:continue
                    group=records[origin-1]['groups'][ri]['evidence']
                    names=['upper300_ocean_heat_index'] if pi==0 else ['air_temperature_c','sea_surface_temperature_c']
                    z=[group[k]['monthly_z'] for k in names]
                    warm=all(v is not None and v>.5 for v in z)
                    for h in range(4):
                        values=d['response'][pi,:,0,ri,h];gains=d['error_gain'][pi,:,0,ri,h]
                        current=float(np.max(np.abs(values[3:6])))
                        for policy in ['current_paraphrases','validation_calibrated']:
                            if policy=='validation_calibrated' and not np.isfinite(threshold[pi,0,ri,h]):continue
                            eta=current if policy=='current_paraphrases' else max(current,threshold[pi,0,ri,h])
                            a,b,c=values[:3]
                            same=bool(a*b>0 and a*c>0)
                            above=bool(a*b>0 and min(abs(a),abs(b))>eta)
                            confirmed=bool(above and a*c>0)
                            improved=bool(np.all(gains[:3]>0))
                            all_rows.append(dict(arm=arm,origin=origin,initialization_year=1979+(origin-1)//12,
                                additional_origin=origin not in PRIOR,process=process,region=region,lead=h+1,policy=policy,
                                cells=int(d['cells'][0,ri]),same_direction=same,confirmed_response=confirmed,
                                independent_null_within_reference=bool(abs(values[6])<=eta),all_removals_error_improved=improved,
                                confirmed_and_error_improved=bool(confirmed and improved),warm_regime=warm,
                                warm_negative_confirmed=bool(warm and confirmed and a<0),
                                delete_response_pp=float(a),delete_error_gain_pp=float(gains[0]),threshold_pp=float(eta)))
    with (DEST/'query_results.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(all_rows[0]));writer.writeheader();writer.writerows(all_rows)
    result={}
    metrics=['same_direction','confirmed_response','independent_null_within_reference','all_removals_error_improved','confirmed_and_error_improved']
    for scope in ['full81','additional73']:
        result[scope]={}
        for policy in ['current_paraphrases','validation_calibrated']:
            result[scope][policy]={}
            for arm in ARMS:
                rows=[r for r in all_rows if r['arm']==arm and r['policy']==policy and (scope=='full81' or r['additional_origin'])]
                n=len(rows);warm=[r for r in rows if r['warm_regime']]
                result[scope][policy][arm]=dict(queries=n,origins=len({r['origin'] for r in rows}),
                    counts={metric:sum(r[metric] for r in rows) for metric in metrics},
                    percentages={metric:100*sum(r[metric] for r in rows)/n if n else None for metric in metrics},
                    warm_queries=len(warm),warm_negative_confirmed=sum(r['warm_negative_confirmed'] for r in warm),
                    median_abs_delete_response_pp=float(np.median([abs(r['delete_response_pp']) for r in rows])) if n else None,
                    mean_delete_error_gain_pp=float(np.mean([r['delete_error_gain_pp'] for r in rows])) if n else None)
    intervals={};rng=np.random.default_rng(20261205)
    for scope in ['full81','additional73']:
        intervals[scope]={}
        for policy in ['current_paraphrases','validation_calibrated']:
            base=[r for r in all_rows if r['arm']=='original' and r['policy']==policy and (scope=='full81' or r['additional_origin'])]
            years=sorted({r['initialization_year'] for r in base})
            if not years:continue
            n=np.array([sum(r['initialization_year']==y for r in base) for y in years])
            draws=rng.integers(0,len(years),size=(5000,len(years)))
            for arm in ARMS[1:]:
                new=[r for r in all_rows if r['arm']==arm and r['policy']==policy and (scope=='full81' or r['additional_origin'])]
                key=lambda r:(r['origin'],r['process'],r['region'],r['lead'])
                assert [key(r) for r in new]==[key(r) for r in base]
                for metric in ['same_direction','confirmed_response','confirmed_and_error_improved']:
                    delta=np.array([sum(r[metric] for r in new if r['initialization_year']==y)-sum(r[metric] for r in base if r['initialization_year']==y) for y in years])
                    boot=100*delta[draws].sum(1)/n[draws].sum(1)
                    intervals[scope][policy+'|'+arm+'|'+metric]=dict(difference_pp=100*delta.sum()/n.sum(),
                        initialization_year_bootstrap95_interval_pp=np.quantile(boot,[.025,.975]).tolist(),years=years)
    dump(DEST/'results.json',dict(status='complete',seed=42,by_subset=result,paired_year_bootstrap=intervals,
        calibration=calibrations,manuscript_changed=False,model_changed=False))
    lines=['固定模型完整时段文本响应复核','种子42；两组校正支路与原预测器均不再训练。','完整81个起报与新增73个起报分别报告；计数单位为过程×区域×提前月组合。','']
    for scope,policies in result.items():
        for policy,arms in policies.items():
            lines.append(scope+' / '+policy)
            for arm,values in arms.items():lines.append(arm+': '+json.dumps(values,ensure_ascii=False))
    (DEST/'结果解读.txt').write_text('\n'.join(lines)+'\n')
    print('FULL_PERIOD_CONFIRMATION_COMPLETE',flush=True)


def main():
    own=(DEST/'runner.lock').open('a+');fcntl.flock(own,fcntl.LOCK_EX|fcntl.LOCK_NB)
    protocol=register()
    status(status='waiting_for_shared_GPU_lock',new_training=False)
    lock=(ROOT/'experiments/official_comparison/runner.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX)
    assert source_hashes()==protocol['predictor_sources']
    env=dict(os.environ,OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',PYTHONDONTWRITEBYTECODE='1')
    for arm in NEW_ARMS:
        status(status='running',arm=arm,new_training=False)
        with (DEST/f'{arm}.log').open('a') as log:
            subprocess.run([str(ROOT/'.venv-ice-compare/bin/python'),'-u',str(Path(__file__).resolve()),'--arm',arm],
                cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True,pass_fds=[lock.fileno()])
    fcntl.flock(lock,fcntl.LOCK_UN)
    status(status='summarizing',new_training=False);summarize()
    assert source_hashes()==protocol['predictor_sources']
    status(status='complete',new_training=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--arm',choices=ARMS);parser.add_argument('--smoke',action='store_true');args=parser.parse_args()
    if args.arm:
        if args.smoke:
            with (ROOT/'experiments/official_comparison/runner.lock').open('a+') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);measure(args.arm,smoke=True)
        else:measure(args.arm)
    else:
        try:main()
        except Exception:status(status='failed',error=traceback.format_exc());raise
