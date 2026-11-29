"""Compare copied historical AF frames on Coulson; never infer bulk reuse."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile

import numpy as np
import zstandard

from pkabench.runtime import atomic_json, digest, require_compute
from pkatrain.augmentation_store import AugmentationStore
from pkatrain.production_graphs import arrays_digest


def run(args):
    require_compute(threads=2)
    inventory=json.loads(args.inventory.read_text())['store-apo-v1']
    if digest(args.records)!=inventory['verification']['files']['records.json']:
        raise ValueError('Historical record digest catalogue changed')
    historical={r['id']:r for r in json.loads(args.records.read_text())}
    rows=[]
    with tarfile.open(args.archive) as archive,AugmentationStore(args.views) as store:
        receipts=json.load(archive.extractfile('receipt.json'))['records']
        metadata=json.load(archive.extractfile('pinder/metadata.json'))
        for row in receipts:
            blob=archive.extractfile(row['archive_member']).read()
            if hashlib.sha256(blob).hexdigest()!=row['sha256']:raise ValueError('Copied frame changed')
            raw=zstandard.ZstdDecompressor().decompress(blob);dims=dict(zip(metadata['dims'],row['dims']))
            offset=0;old={}
            for name in metadata['fields']:
                shape=tuple(dims[x] if isinstance(x,str) else x for x in metadata['shapes'][name])
                dtype=np.dtype(metadata['dtypes'][name]);count=int(np.prod(shape))
                old[name]=np.frombuffer(raw,dtype,count=count,offset=offset).reshape(shape)
                offset+=count*dtype.itemsize
            if offset!=len(raw) or arrays_digest(old,metadata['fields'])!=historical[row['id']]['arrays_sha256']:
                raise ValueError('Historical build digest differs: '+row['id'])
            current=store.raw('pinder:'+row['id'])['arrays']
            raw_coordinate=float(np.max(np.abs(old['backbone'][:,:12]-current['backbone'][:,:12])))
            # The old backbone side table precedes artificial free-partner
            # separation; the new table and graph share their coordinate frame.
            # Remove only a proved integral 1000-A x translation, never fit away
            # a conformational difference.
            adjusted=current['backbone'][:,:12].reshape(-1,4,3).copy()
            translations={}
            for chain in np.unique(old['backbone'][:,12]):
                mask=old['backbone'][:,12]==chain
                delta=np.median(adjusted[mask,1]-old['backbone'][mask,3:6],axis=0)
                translation=np.array([round(float(delta[0])/1000)*1000,0,0],np.float32)
                if np.max(np.abs(delta-translation))>.002:raise ValueError('Unexpected legacy coordinate convention')
                adjusted[mask]-=translation;translations[str(chain)]=translation.tolist()
            coordinate=float(np.max(np.abs(old['backbone'][:,:12]-adjusted.reshape(-1,12))))
            identities={k:np.array_equal(old[k],current[k]) for k in ['nodes','node_mask','query_residue','query_group','site_residue','site_type','query_site']}
            identities['backbone_chain_and_sequence']=np.array_equal(old['backbone'][:,12:],current['backbone'][:,12:])
            shape_equal={k:old[k].shape==current[k].shape for k in ['neighbors','site_neighbors']}
            edge_differences={k:float(np.max(np.abs(old[k]-current[k]))) if old[k].shape==current[k].shape else None for k in ['edge','site_edge']}
            rsa=float(np.max(np.abs(old['rsa_free_apo']-current['rsa_free_alt'])))
            rows.append(dict(id=row['id'],historical_build_digest_verified=True,coordinate_max_abs_A=coordinate,
                raw_coordinate_max_abs_A=raw_coordinate,known_free_separation_translations=translations,
                native_identity_checks=identities,neighbor_shape_equal=shape_equal,edge_max_abs=edge_differences,rsa_max_abs=rsa,
                geometry_reconstruction_agrees=coordinate<.002 and all(identities.values()),
                legacy_adoption_requires_full_record_policy_and_provenance_qualification=True))
    summary=dict(status='sampled_legacy_af_comparison_complete',records=len(rows),rows=rows,
        all_historical_build_digests_verified=True,reconstruction_agrees=sum(r['geometry_reconstruction_agrees'] for r in rows),
        archive_sha256=digest(args.archive),bulk_reuse_qualified=False)
    atomic_json(args.output,summary)
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['inventory','records','archive','views','output']:p.add_argument('--'+name,type=Path,required=True)
    run(p.parse_args())
