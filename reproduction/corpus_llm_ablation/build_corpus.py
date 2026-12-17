"""Serialize independently ablatable, source-linked forecast evidence cards."""
from pathlib import Path
import calendar,csv,hashlib,json,shutil
import numpy as np
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent;C=OUT/'corpus'
VARIANTS=['full','without_calendar','without_process','without_regions','without_tendency','repaired_global','stale_12m']
PHASES=['winter growth','winter growth','late-winter maximum transition','spring transition','early retreat','summer melt','summer melt','late melt','summer-minimum transition','autumn freeze-up','autumn freeze-up','winter growth']
KNOWLEDGE=[
 {'id':'cold_growth','statement':'Cold air and recent ice increase provide a thermodynamic growth context.','source':'https://nsidc.org/learn/parts-cryosphere/sea-ice/science-sea-ice'},
 {'id':'surface_warming','statement':'Joint warm air and ocean-surface anomalies provide a surface-melt preconditioning context.','source':'https://nsidc.org/learn/parts-cryosphere/sea-ice/science-sea-ice'},
 {'id':'radiative_input','statement':'Above-reference net shortwave input supplies a radiative energy cue for the ice surface.','source':'https://nsidc.org/learn/parts-cryosphere/sea-ice/science-sea-ice'},
 {'id':'ocean_memory','statement':'An above-reference upper-ocean heat reservoir supplies a slow thermal-memory cue.','source':'https://www.ecmwf.int/en/forecasts/dataset/ocean-reanalysis-system-5'},
 {'id':'mixing_context','statement':'Deep mixed layers with an anomalous heat reservoir identify a vertical-exchange context.','source':'https://www.ecmwf.int/en/forecasts/dataset/ocean-reanalysis-system-5'},
 {'id':'wind_marginal_ice','statement':'Strong winds over marginal ice identify a setting for ice redistribution.','source':'https://nsidc.org/learn/parts-cryosphere/sea-ice/science-sea-ice'}]

def dump(path,d):
 tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(d,indent=2,allow_nan=False));tmp.replace(path)
def finite(x):return float(x) if np.isfinite(x) else None

def main():
 manifest=json.loads((C/'evidence_manifest.json').read_text());a=np.load(C/'evidence_arrays.npz')
 val,an,z,d1,d3=[a[k] for k in ['values','anomalies','zscores','delta1','delta3']]
 fields=[d['name'] for d in manifest['fields']];idx={k:i for i,k in enumerate(fields)};regions=manifest['regions']
 rules=np.zeros((528,8,len(KNOWLEDGE)),dtype=bool)
 for t in range(528):
  for r in range(8):
   v=lambda key:val[t,r,idx[key]];zz=lambda key:z[t,r,idx[key]];change=d1[t,r,idx['sic_fraction']]
   rules[t,r]=[np.isfinite(change) and change>.01 and v('air_temperature_c')<0,
      zz('air_temperature_c')>.5 and zz('sea_surface_temperature_c')>.5,
      zz('net_shortwave_index')>1,
      zz('upper300_ocean_heat_index')>1,
      zz('mixed_layer_depth_density003_m')>1 and zz('upper700_ocean_heat_index')>.5,
      zz('surface_wind_speed_ms')>1 and v('marginal_ice_fraction')>.05]
 np.save(C/'process_rule_flags.npy',rules)
 dump(C/'process_knowledge.json',{'role':'conditional process cues linked to measured antecedents','rules':KNOWLEDGE,'activation_thresholds':{'cold_growth':'delta1 SIC > 0.01 and air temperature <0 degC','surface_warming':'air and SST z > 0.5','radiative_input':'net-shortwave z>1','ocean_memory':'OHC300 z>1','mixing_context':'MLD003 z>1 and OHC700 z>0.5','wind_marginal_ice':'surface wind z>1 and marginal-ice ocean fraction>0.05'}})
 states=[];records=[]
 def period(t):return f'{1979+t//12:04d}-{1+t%12:02d}'
 def calendar_text(t):
  month=t%12
  future=[calendar.month_name[(month+j)%12+1] for j in range(1,5)]
  return f'Observation month {period(t)} ({calendar.month_name[month+1]}). Calendar phase: {PHASES[month]}. The four forecast target calendar months are '+', '.join(future)+'.'
 def state_text(t,r,basic=False):
  get=lambda k:val[t,r,idx[k]];zz=lambda k:z[t,r,idx[k]];aa=lambda k:an[t,r,idx[k]]
  if not np.isfinite(get('sic_fraction')):return 'Current SIC and paired environmental summaries are unavailable: the source product has no valid ocean cells in this sector for this month.'
  pieces=[f"Observed SIC {get('sic_fraction')*100:.2f} percent",f"valid SIC coverage {get('valid_sic_coverage')*100:.1f} percent",f"geodesic ice area {get('ice_area_million_km2'):.4f} million km2",f"ice extent at the 15-percent threshold {get('ice_extent_million_km2'):.4f} million km2",f"marginal-ice ocean fraction (15-80 percent SIC) {get('marginal_ice_fraction')*100:.1f} percent",f"compact-ice ocean fraction (at least 80 percent SIC) {get('compact_ice_fraction')*100:.1f} percent"]
  for key,label,unit in [('air_temperature_c','near-surface air temperature','degC'),('sea_surface_temperature_c','sea-surface temperature','degC'),('air_temperature_500hpa_c','500-hPa air temperature','degC'),('sea_level_pressure_hpa','sea-level pressure','hPa'),('surface_wind_speed_ms','surface wind speed','m/s'),('mixed_layer_depth_density001_m','mixed-layer depth at density increase 0.01 kg/m3','m'),('mixed_layer_depth_density003_m','mixed-layer depth at density increase 0.03 kg/m3','m')]:
   pieces.append(f'{label} {get(key):.2f} {unit}')
  if not basic:
   pieces.extend([f"SIC departure {aa('sic_fraction')*100:+.2f} percentage points",f"air-temperature departure {aa('air_temperature_c'):+.2f} K",f"sea-surface-temperature departure {aa('sea_surface_temperature_c'):+.2f} K"])
  for key,label in [('upper300_ocean_heat_index','upper-300m ocean heat'),('upper700_ocean_heat_index','upper-700m ocean heat'),('net_shortwave_index','down-minus-up shortwave'),('upper_air_zonal_flow_index','upper-air zonal-flow'),('geopotential_250_index','250-hPa geopotential'),('geopotential_500_index','500-hPa geopotential')]:
   pieces.append(f'{label} index {zz(key):+.2f} monthly training-reference standard deviations')
  return '; '.join(pieces)+'.'
 def tendency_text(t,r):
  pieces=[]
  for lag,arr in [(1,d1),(3,d3)]:
   d=arr[t,r,idx['sic_fraction']]
   if np.isfinite(d):
    pieces.append(f"Over the preceding {lag} month(s), common-valid-cell SIC changed {d*100:+.2f} percentage points and ice area changed {arr[t,r,idx['ice_area_million_km2']]:+.4f} million km2")
    pieces.append(f"air temperature changed {arr[t,r,idx['air_temperature_c']]:+.2f} K, sea-surface temperature {arr[t,r,idx['sea_surface_temperature_c']]:+.2f} K, and surface wind speed {arr[t,r,idx['surface_wind_speed_ms']]:+.2f} m/s")
   else:pieces.append(f'The preceding {lag}-month tendency is unavailable because a required regional observation is missing or predates the archive')
  return '; '.join(pieces)+'.'
 def process_text(t,r):
  active=[KNOWLEDGE[j]['statement'] for j in range(len(KNOWLEDGE)) if rules[t,r,j]]
  return 'Conditional process cues: '+' '.join(active) if active else 'Conditional process cues: no threshold-defined cue is active.'
 def groups(t,variant):
  if variant=='stale_12m':return groups(t-12,'full') if t>=12 else ['Historical evidence before the archive is unavailable.']*8
  use_phase=variant!='without_calendar';use_process=variant!='without_process';use_history=variant not in ['without_tendency','repaired_global'];use_regions=variant not in ['without_regions','repaired_global']
  result=[]
  for r in range(8):
   components=[f"Historical evidence for {regions[r]['name']}."]
   if use_phase:components.append(calendar_text(t))
   components.append(state_text(t,r,basic=variant=='repaired_global'))
   if use_history:components.append(tendency_text(t,r))
   if use_process:components.append(process_text(t,r))
   result.append(' '.join(components))
  if not use_regions:result=[result[0]]*8
  return result
 allgroups={variant:[] for variant in VARIANTS}
 for t in range(528):
  facts=[]
  for r,region in enumerate(regions):
   evidence={}
   for f,name in enumerate(fields):
    evidence[name]={'value':finite(val[t,r,f]),'monthly_anomaly':finite(an[t,r,f]),'monthly_z':finite(z[t,r,f]),'change_1m':finite(d1[t,r,f]),'change_3m':finite(d3[t,r,f]),'unit':manifest['fields'][f]['unit'],'evidence_id':f'{period(t)}/{region["id"]}/{name}'}
   facts.append({'region':region['id'],'evidence':evidence,'active_process_rules':[KNOWLEDGE[j]['id'] for j in range(len(KNOWLEDGE)) if rules[t,r,j]]})
  record={'month':period(t),'latest_observation_month_index':t,'reference_fit_period':'1979--2010','historical_indices':{'1m':t-1 if t>=1 else None,'3m':t-3 if t>=3 else None},'calendar_target_months':[period(t+j) for j in range(1,5)],'groups':facts}
  records.append(record)
  for variant in VARIANTS:allgroups[variant].append(groups(t,variant))
 with (C/'DPSI_evidence.jsonl').open('w') as f:
  for record in records:f.write(json.dumps(record,allow_nan=False)+'\n')
 for variant,rows in allgroups.items():
  dump(C/(variant+'_groups.json'),rows)
  combined=[' '.join(dict.fromkeys(row)) for row in rows]
  (C/(variant+'.txt')).write_text('\n'.join(combined)+'\n')
 # A registry deduplicates identical cards across ablations before LLM encoding.
 registry=[];lookup={};indices={}
 for variant,rows in allgroups.items():
  array=[]
  for row in rows:
   ids=[]
   for text in row:
    if text not in lookup:lookup[text]=len(registry);registry.append(text)
    ids.append(lookup[text])
   array.append(ids)
  indices[variant]=array
 dump(C/'text_registry.json',registry);dump(C/'text_indices.json',indices)
 # Information-matched numerical control: complete scalar evidence and missingness.
 numerical=np.concatenate([val,an,z,d1,d3],-1);missing=~np.isfinite(numerical)
 numerical=np.nan_to_num(numerical,nan=0.,posinf=0.,neginf=0.)
 cal=np.zeros((528,8,15),dtype=np.float64)
 for t in range(528):
  m=t%12;cal[t,:,m]=1;cal[t,:,12]=np.sin(2*np.pi*m/12);cal[t,:,13]=np.cos(2*np.pi*m/12);cal[t,:,14]=(1979+t//12-1979)/44
 region_code=np.broadcast_to(np.eye(8)[None],(528,8,8))
 features=np.concatenate([numerical,missing.astype(float),cal,rules.astype(float),region_code],-1)
 fit=features[:384].reshape(-1,features.shape[-1]);mean=fit.mean(0);std=fit.std(0);std[std<1e-8]=1
 normalized=(features-mean)/std;numeric=np.zeros((528,8,1536),np.float32);numeric[:,:,:features.shape[-1]]=normalized.astype(np.float32)
 np.save(C/'numeric_control_1536.npy',numeric);np.savez(C/'numeric_control_transform.npz',mean=mean,std=std)
 report={'status':'complete','monthly_records':528,'cards_per_record':8,'regional_cards':528*7,'fields_per_card':len(fields),'quantitative_evidence_slots':int(np.isfinite(np.stack([val,an,z,d1,d3],-1)).sum()),'text_registry_unique_cards':len(registry),'content_variants':VARIANTS,'numeric_control_dimension':features.shape[-1],'reference_fit_months':[0,384],'forecast_information_rule':'only current/historical fields; future calendar labels are deterministic; no target observations serialized','full_text_sha256':hashlib.sha256((C/'full.txt').read_bytes()).hexdigest(),'cue_type':'conditional associations from explicitly linked observed antecedents','source_manifest':'evidence_manifest.json'}
 # Replace the requested human-readable corpus only after the complete build passes.
 full=(C/'full.txt').read_text().splitlines();assert len(full)==528 and len(set(full))==528
 valid_sic=val[:,:,idx['sic_fraction']];known=np.isfinite(valid_sic)
 assert np.all((valid_sic[known]>=0)&(valid_sic[known]<=1))
 assert all(' nan' not in text.lower() and ' inf' not in text.lower() for text in registry)
 report['missing_current_SIC_cards']=int((~known).sum())
 assert np.isfinite(numeric).all()
 backup=OUT/'archive';backup.mkdir(exist_ok=True)
 for name in ['DPSI.txt','data_preprocess/monthly_text_data.txt','data_preprocess/prompt_embeddings.npy']:
  p=ROOT/'IceDreamer-main'/name;dest=backup/Path(name).name
  if not dest.exists():shutil.copy2(p,dest)
 shutil.copy2(C/'full.txt',ROOT/'IceDreamer-main/DPSI.txt')
 from link_rule_evidence import main as link_evidence
 link_evidence()
 dump(C/'corpus_report.json',report)
 print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':main()
