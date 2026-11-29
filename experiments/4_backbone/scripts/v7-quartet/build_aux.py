"""Packed native SAbDab auxiliaries; no model training or new pKAI labels."""
import io,json,os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from pkabench.runtime import require_compute,atomic_json,digest
from pkatrain.augmentation_store import AugmentationStore,ReleaseWriter
from pkatrain import production_residue as pr
from pkatrain.production_graphs import ProductionStore
from pkatrain.production_inputs import _sequence_index

H=Path.home(); R=H/'_runtime/sabdab-v7-native-training-v1'
OUT=H/'fv-units-inbox/edge-spectral/v7-quartet/finish/sabdab-aux'

def init():
 global P,L,G
 P=AugmentationStore(H/'_runtime/sabdab-v7-build-audit-v1/sabdab/prepared')
 L=AugmentationStore(H/'_runtime/sabdab-v7-pkai-build-v1/full/labels')
 G=ProductionStore(R/'graphs-v2/training/gqt-production-v2/sabdab/store-v2')

def one(row):
 from biotite.structure.io import pdbx
 from jaxpropka.topology import load_topology
 uid='sabdab:'+row['id'];frame=P.raw(uid);meta=frame['metadata']['structure'];label=L.raw(uid)['metadata']
 assert label['prepared_frame_sha256']==P.by_id[uid]['sha256']
 assert row['teacher_frame_sha256']==L.by_id[uid]['sha256']
 assert row['native_coordinate_sha256']==meta['native_coordinate_sha256']
 atoms=pdbx.get_structure(pdbx.CIFFile.read(io.StringIO(frame['arrays']['canonical_cif'].tobytes().decode())),model=1,altloc='occupancy',use_author_fields=True,include_bonds=True)
 t=load_topology(atoms,gap_policy='cap',freeze_disulfides=True);raw=G.raw(row['id'])
 side=np.array([{'A':0,'B':1}[meta['side_by_chain'][k.chain]] for k in t.keys],np.int8)
 assert np.array_equal(side,row['residue_side'])
 assert np.array_equal(t.native_index,raw['nodes'][:,:20].argmax(1))
 # Verify every qualified graph target against the same prepared teacher frame.
 vals={s:{tuple(r[:4]):r[4] for r in v} for s,v in label['labels']['pkai'].items()}
 from jaxpropka.parameters import GROUPS
 for q,(r,g) in enumerate(zip(raw['query_residue'],raw['query_group'])):
  k=t.keys[int(r)];key=(k.chain,k.number,k.insertion,GROUPS[int(g)])
  assert np.array_equal(raw['targets'][:,q],np.array([vals['AB'][key],vals[meta['side_by_chain'][k.chain]][key]],np.float32))
 rsa,chain,i,j,d=pr.residue_geometry(atoms,t.keys,side)
 # Physical chain codes follow topology, independently of sorted CIF names.
 chain=np.asarray(t.chain_index,np.int16)
 bb=np.concatenate((np.asarray(t.backbone).reshape(len(chain),12),chain[:,None],_sequence_index(chain)[:,None]),1).astype(np.float32)
 lookup={(k.chain,k.number,k.insertion):x for x,k in enumerate(t.keys)}
 sg=[];idx=[]
 for a in atoms:
  if a.res_name=='CYS' and a.atom_name=='SG':
   k=(str(a.chain_id),int(a.res_id),str(a.ins_code).strip())
   if k in lookup: idx.append(lookup[k]);sg.append(a.coord)
 ss=[]
 for x in range(len(idx)):
  for y in range(x+1,len(idx)):
   if np.linalg.norm(sg[x]-sg[y])<2.3:ss.append((idx[x],idx[y]))
 arrays=dict(backbone=bb,rsa=np.nan_to_num(rsa,nan=-1),chain=chain,side=side,i=i,j=j,d=d,ss_pairs=np.asarray(ss,np.int32).reshape(-1,2))
 return row['id'],dict(native_coordinate_sha256=row['native_coordinate_sha256'],teacher_frame_sha256=row['teacher_frame_sha256'],prepared_frame_sha256=P.by_id[uid]['sha256'],query_targets_verified=row['q'],rsa_free_unit='biological-side',pesto='absent; existing recipe random fallback'),arrays

if __name__=='__main__':
 require_compute(threads=24,allow_comp1400=True)
 rows=json.loads((R/'candidate-manifests-v2/sabdab.json').read_text())['records']
 rows=[r for r in rows if r['split']=='val' or r['min_fraction']<=.5+1e-12]
 with ReleaseWriter(OUT,dict(pool='pool-v7-native-v1',fraction=.5,structures='same prepared native frames as pKAI',builder_sha256=digest(__file__))) as writer:
  with ProcessPoolExecutor(23,initializer=init) as ex:
   for n,(cid,meta,a) in enumerate(ex.map(one,rows,chunksize=2),1):
    writer.add(cid,meta,a)
    if n%100==0:print(n,len(rows),flush=True)
  result=writer.finish(expected_ids=[r['id'] for r in rows])
 atomic_json(OUT.parent/'aux-result.json',dict(records=len(rows),bytes=result['compressed_bytes'],passed=True))
