"""Shared data; normalization and monthly climatology fitted on 1979-2010 only."""
from pathlib import Path
import json
import numpy as np

import argparse
p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--sic',required=True);p.add_argument('--land',required=True);p.add_argument('--output',required=True);args=p.parse_args()
ROOT=Path(__file__).resolve().parent
OUT=Path(args.output);OUT.mkdir(parents=True,exist_ok=True)
SOURCE=Path(args.source)

def main():
    target = OUT
    target.mkdir(exist_ok=True)
    times = json.loads((ROOT/'data/time_dict.json').read_text())
    modes = json.loads((ROOT/'data/preprocess_dict.json').read_text())
    (OUT/'time_dict.json').write_text(json.dumps(times, indent=2))
    (OUT/'preprocess_dict.json').write_text(json.dumps(modes, indent=2))
    manifest = {'fit_period': '1979-01/2010-12', 'input_channels': sum(times.values()), 'variables': {}}
    for name, history in times.items():
        dest = target/f'{name}.npy'
        if name == 'sic':
            raw = np.load(Path(args.sic), mmap_mode='r')[:,:,:528]
            arr = np.ascontiguousarray(raw.transpose(2,0,1))
            assert np.isfinite(arr).all() and arr.min() >= 0 and arr.max() <= 1
            np.save(dest, arr)
            manifest['variables'][name] = {'mode': 'concentration_0_1', 'history': history}
        else:
            group = 'ORAS5' if name in ('ohc300','ohc700','mld001','mld003') else 'ERA5'
            rawpath = SOURCE/group/'abs'/f'{name}_1979-01_2022-12.npy'
            raw = np.load(rawpath,mmap_mode='r')
            arr = np.ascontiguousarray(raw[:,:,:528].transpose(2,0,1), dtype=np.float32)
            assert np.isfinite(arr).all(), name
            if modes[name] == 'anomaly':
                clim = np.stack([arr[m:384:12].mean(axis=0, dtype=np.float64) for m in range(12)])
                for m in range(12):
                    arr[m::12] -= clim[m].astype(np.float32)
            mean = float(arr[:384].mean(dtype=np.float64))
            std = float(arr[:384].std(dtype=np.float64))
            assert std > 0 and np.isfinite(std)
            arr -= mean
            arr /= std
            assert np.isfinite(arr).all(), name
            np.save(dest, arr)
            manifest['variables'][name] = {'mode': modes[name], 'history': history, 'mean': mean, 'std': std, 'source': str(rawpath)}
        print(name, arr.shape, flush=True)
    mask = np.load(Path(args.land)) >= 1
    np.save(target/'mask.npy',mask)
    sic = np.load(target/'sic.npy', mmap_mode='r')
    clim = np.stack([sic[m:384:12].mean(axis=0) for m in range(12)])
    np.save(target/'sic_climatology.npy',clim)
    manifest['ocean_pixels'] = int(mask.sum())
    manifest['splits'] = {'train': [0,384], 'val': [384,432], 'test': [432,528]}
    (target/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print('Prepared:', manifest['input_channels'], 'channels;', manifest['ocean_pixels'], 'ocean pixels', flush=True)

if __name__ == '__main__':
    main()
