"""Meaning-preserving training views of every card, using frozen existing templates."""
import json
import sys
import numpy as np
from common import ROOT, OUT, CORPUS, GROUND, read, dump, sha


def main():
    sys.path.insert(0, str(GROUND))
    from definitions import RULES, edit_card
    cards = read(CORPUS / 'full_groups.json')
    knowledge = {r['id']: r['statement'] for r in read(CORPUS / 'process_knowledge.json')['rules']}
    records = [json.loads(line) for line in (CORPUS / 'DPSI_evidence.jsonl').open()]
    # Compose equivalent sentences directly; sequential edit_card calls would no
    # longer satisfy its assertion that the unmodified original suffix is present.
    from definitions import PARAPHRASES
    registry = []
    lookup = {}
    indices = {}
    changed = {}
    for view, paraphrase_index in [('joint_paraphrase1', 0), ('joint_paraphrase2', 1)]:
        ids = np.full((528, 8), -1, dtype=np.int32)
        count = 0
        for t in range(528):
            for r in range(8):
                active = records[t]['groups'][r]['active_process_rules']
                if not active:
                    continue
                prefix, sep, suffix = cards[t][r].partition(' Conditional process cues: ')
                assert sep and suffix == ' '.join(knowledge[k] for k in active)
                text = prefix + sep + ' '.join(PARAPHRASES[k][paraphrase_index] for k in active)
                if text not in lookup:
                    lookup[text] = len(registry)
                    registry.append(text)
                ids[t, r] = lookup[text]
                count += 1
        indices[view] = ids.tolist()
        changed[view] = count
    from fact_views import make_view
    origins=[453,454,484,485,497,501,508,509]
    required=sorted({t for origin in origins for t in range(origin-12,origin)})
    fact_audit=[]
    for process in ['ocean_memory','surface_warming']:
        for edit in ['facts_delete','facts_redact','facts_paraphrase']:
            view=process+'__'+edit
            ids=np.full((528,8),-1,dtype=np.int32)
            for t in required:
                for r in range(8):
                    active=records[t]['groups'][r]['active_process_rules']
                    text,facts=make_view(cards[t][r],active,knowledge,process,edit,PARAPHRASES)
                    if text not in lookup:
                        lookup[text]=len(registry);registry.append(text)
                    ids[t,r]=lookup[text]
                    fact_audit.append(dict(month_index=t,source=r,process=process,edit=edit,
                        quantitative_clauses=facts,removed_related_cues=([k for k in active if k in __import__('fact_views').DEPENDENTS[process]] if edit!='facts_paraphrase' else [])))
            indices[view]=ids.tolist();changed[view]=len(required)*8
    dump(OUT/'fact_view_audit.json',fact_audit)
    dump(OUT / 'new_text_registry.json', registry)
    dump(OUT / 'view_indices.json', indices)
    targets = np.zeros((528, 8, 3), dtype=np.float32)
    valid_targets = np.zeros_like(targets, dtype=bool)
    names = ['upper300_ocean_heat_index', 'air_temperature_c', 'sea_surface_temperature_c']
    for t, record in enumerate(records):
        for r, group in enumerate(record['groups']):
            for k, name in enumerate(names):
                value = group['evidence'][name]['monthly_z']
                if value is not None and np.isfinite(value):
                    targets[t, r, k] = np.clip(value, -5, 5)
                    valid_targets[t, r, k] = True
    assert np.isfinite(targets).all()
    np.save(OUT / 'historical_targets.npy', targets)
    np.save(OUT / 'historical_targets_valid.npy', valid_targets)
    dump(OUT / 'views_manifest.json', dict(status='complete', new_cards=len(registry),
        changed_by_view=changed, training_paraphrase_coverage='all528 months',
        training_paraphrase_numerical_prefixes_preserved=True,
        fact_intervention_months=required,fact_intervention_scope='thermal facts plus dependent cues; SIC and unrelated observations retained',
        original_corpus_changed=False, targets='contemporaneous historical thermal z-scores, clipped to [-5,5]; unavailable targets masked',
        valid_historical_targets=int(valid_targets.sum()), unavailable_historical_targets=int((~valid_targets).sum()),
        registry_sha256=sha(OUT / 'new_text_registry.json'), indices_sha256=sha(OUT / 'view_indices.json')))
    print('REPAIR_TRAINING_VIEWS_COMPLETE', len(registry), flush=True)


if __name__ == '__main__':
    main()
