"""Run the repaired paired-source loader in the existing native loader environment."""
import argparse,json,sys
from pathlib import Path
import numpy as np
from pkabench.runtime import require_compute,atomic_json
from pkatrain import production_loading as pl
from pkatrain.loading import BucketPolicy,LoaderConfig
from pkatrain.augmentation_store import AugmentationStore

def run(manifest_path,release_path,output):
    require_compute(threads=4)
    manifest=json.loads(manifest_path.read_text())
    records=json.loads((Path(manifest['store'])/'records.json').read_text())
    store=AugmentationStore(release_path);policy=BucketPolicy.from_json(manifest['bucket_policy'])
    source=pl.source_from_manifest(manifest,config=LoaderConfig(workers=2),fraction=.5);checks=[]
    try:
        sample=[]
        for role in ['train','val']:
            candidates=[r for r in records if r['split']==role]
            for bucket in policy.bounds:
                rr=[r for r in candidates if policy.bucket(r['n'])==str(bucket)]
                if rr:
                    rr.sort(key=lambda r:(not store.by_id['sabdab:'+r['id']]['summary'].get('repair_needed',False),r['id']))
                    sample.append(rr[0])
        for row in sample:
            cid=row['id'];raw=source.store.raw(cid);batch=source.load([cid]);q=row['q'];n=row['n']
            assert np.array_equal(batch[1][0,:,:q],raw['targets'])
            assert batch[2][0,:q].all() and not batch[2][0,q:].any()
            assert batch[-1][0] and not batch[-1][1:].any()
            for value in batch[0].values():
                if hasattr(value,'dtype') and value.dtype.kind=='f':assert np.isfinite(value).all()
            md=store.raw('sabdab:'+cid)['metadata'];side=np.asarray(next(r for r in manifest['records'] if r['id']==cid)['residue_side'])
            same=side[raw['neighbors']]==side[:,None];expected=raw['edge_mask']&same
            assert np.array_equal(expected,raw['branch_edge_mask'][1])
            cross=~same;assert not (raw['branch_edge_mask'][1]&cross).any()
            abag=md['structure']['side_by_chain'];abchains=[c for c,s in abag.items() if s=='A'];agchains=[c for c,s in abag.items() if s=='B']
            assert abchains and agchains
            checks.append(dict(id=cid,role=row['split'],n=n,q=q,antibody_chains=abchains,antigen_chains=agchains,
                repair_needed=md['result']['repair_needed'],new_heavy_atoms=md['result']['qc'].get('new_heavy_atoms',0),
                whole_Fv_single_side=True,finite=True,labels_exact=True))
    finally:source.close()
    if not checks:raise ValueError('Loader check selected no records')
    if not all(any(r['role']==role and r['repair_needed'] for r in checks) for role in ['train','val']):
        raise ValueError('Loader probe must include physically repaired records in both published roles')
    if not any(len(r['antibody_chains'])>1 for r in checks):raise ValueError('Loader probe must include a whole H+L antibody')
    atomic_json(output,dict(status='passed',records=checks,source_class='PairedSource',candidate_path=str(manifest_path),
        one_path_change='Point the source-aware v7 loader at candidate.json; shared PINDER/pKPDB manifests retained.',
        graph_featuriser_commit='5311242',python=sys.version,release_active=False,model_training_performed=False))
    store.close()

if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__)
    for name in ['manifest','release','output']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();run(a.manifest,a.release,a.output)
