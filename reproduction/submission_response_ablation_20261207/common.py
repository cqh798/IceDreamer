"""Isolated repair study. All earlier model, corpus and result files are read-only."""
from pathlib import Path
import hashlib
import json
import os
import time

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
BASE = ROOT / 'experiments/lead4_comparison'
CORPUS = ROOT / 'experiments/corpus_llm_ablation/corpus'
GROUND = ROOT / 'experiments/process_grounding'
FULL = ROOT / 'experiments/corpus_llm_ablation/embeddings/deepseek/full.npy'
WEIGHTS = ROOT / 'experiments/deepseek_ablation/runs/uniform_routing_seed42/best.pt'
ARMS = ['residual_observation', 'residual_consistency']
LOSS_WEIGHTS = {
 'residual_observation': {'forecast':1.,'physical':.001,'latent':0.,'coefficient':0.},
 'residual_consistency': {'forecast':1.,'physical':0.,'latent':.001,'coefficient':.01}}


def read(path):
    return json.loads(Path(path).read_text())


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def status(**data):
    dump(OUT / 'status.json', dict(pid=os.getpid(), updated_unix=time.time(), **data))


def source_hashes():
    files = list(OUT.glob('*.py')) + [OUT / 'protocol.json', FULL, WEIGHTS,
        ROOT / 'experiments/corpus_llm_ablation/model_adapter.py',
        ROOT / 'experiments/corpus_llm_ablation/dataset.py',
        ROOT / 'experiments/deepseek_ablation/fixed_model.py',
        BASE / 'train_compare.py', BASE / 'time_dict.json',
        CORPUS / 'DPSI_evidence.jsonl', CORPUS / 'routing_weights.npy']
    files += list((ROOT / 'IceDreamer-main/Model/IceDreamer').glob('IceDreamer*.py'))
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(files)}
