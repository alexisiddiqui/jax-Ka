"""Real paired-source smoke check of each tier and both label policy settings."""
import json,sys
from pathlib import Path
import numpy as np
from pkabench.runtime import require_compute,atomic_json
from pkatrain.production_loading import source_from_manifest
from pkatrain.loading import LoaderConfig


def run():
    require_compute(threads=4);root=Path.home()/'_runtime/sabdab-v7-repair-v2'
    path=root/'graphs/training/gqt-production-v2/sabdab/manifest-v1.json';manifest=json.loads(path.read_text())
    assert manifest['exclude_rebuilt_site_labels'] is True
    policy_rows=manifest['records'];sample=[]
    for tier in ['full','sidechain_only','native']:
        for role in ['train','val']:
            rows=[r for r in policy_rows if r['repair_tier']==tier and r['split']==role]
            # Include changed chemistry and whole H+L units where available.
            rows.sort(key=lambda r:(not any(r['query_functional_atoms_rebuilt']),not (sum(v=='A' for v in r['biological_side_by_chain'].values())>1),r['n'],r['id']))
            sample.extend(rows[:3])
    assert {r['repair_tier'] for r in sample}=={'full','sidechain_only','native'}
    on=source_from_manifest(manifest,config=LoaderConfig(workers=1),fraction=.5)
    off=source_from_manifest(manifest,config=LoaderConfig(workers=1),fraction=.5,exclude_rebuilt_site_labels=False)
    results=[]
    try:
        for row in sample:
            cid=row['id'];raw=on.store.raw(cid);a=on.load([cid]);b=off.load([cid]);q=row['q']
            excluded=np.array(row['query_functional_atoms_rebuilt'])|np.array(row['query_modelled_residue'])
            assert np.array_equal(a[2][0,:q],~excluded)
            assert b[2][0,:q].all() and not a[2][0,q:].any() and not b[2][0,q:].any()
            assert np.array_equal(a[1][0,:,:q],raw['targets']) and np.array_equal(a[1],b[1])
            assert a[-1][0] and not a[-1][1:].any()
            for key,value in a[0].items():
                assert np.array_equal(value,b[0][key]),key
                if hasattr(value,'dtype') and value.dtype.kind=='f':assert np.isfinite(value).all(),key
            side=np.asarray(row['residue_side']);same=side[raw['neighbors']]==side[:,None]
            assert np.array_equal(raw['branch_edge_mask'][1],raw['edge_mask']&same)
            site_side=side[raw['site_residue']];same_site=site_side[raw['site_neighbors']]==site_side[:,None]
            assert np.array_equal(raw['branch_site_edge_mask'][1],raw['site_edge_mask']&same_site)
            chains=row['biological_side_by_chain'];ab=[c for c,v in chains.items() if v=='A'];ag=[c for c,v in chains.items() if v=='B']
            assert ab and ag
            results.append(dict(id=cid,repair_tier=row['repair_tier'],role=row['split'],n=row['n'],queries=q,usable_default=int((~excluded).sum()),usable_option_false=q,
                antibody_chains=ab,antigen_chains=ag,whole_Fv_single_side=True,labels_exact=True,graphs_unchanged_between_settings=True,finite=True))
    finally:on.close();off.close()
    assert any(len(r['antibody_chains'])>1 for r in results)
    assert any(r['usable_default']<r['queries'] for r in results)
    atomic_json(root/'loader-check.json',dict(status='passed',source_class='PairedSource',records=results,both_label_settings_tested=True,
        default_exclude_rebuilt_site_labels=True,python=sys.version,release_active=False,model_training_performed=False))

if __name__=='__main__':run()
