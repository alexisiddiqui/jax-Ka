"""Audit Fv chain mapping; package existing native meshes and paired descriptors."""
import argparse,csv,json,os,zlib
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from pkabench.runtime import atomic_json,require_compute,digest
from pkatrain.masif_store import MaSIFStore
from pkatrain import production_residue as pr
from pkatrain.gqt_paired_pinder import _read_cif_gz
from jaxpropka.topology import load_topology
from diagnose import read,rows,ROOT
from residue_centres import covered_tokens
from sanity import orientations

SOURCE=Path('/home/coulson/oc/lina4225/_runtime/jax-Ka/pkabench')


def key(k):return str(k.chain),int(k.number),str(k.insertion).strip()


def mapping(root,out,store):
    audit=read(out/'header-audit.json');fvs=[r for r in rows() if r.get('unit')=='Fv'];result=[]
    for row in fvs:
        cid=row['id'];meta=read(SOURCE/'pretraining/pinder-pkai-fv-v1/entries'/cid/'structure.json')
        newtop=load_topology(_read_cif_gz(SOURCE/'pretraining/pinder-pkai-fv-v1/entries'/cid/'AB.cif.gz'),gap_policy='cap',freeze_disulfides=True);newidx={key(k):i for i,k in enumerate(newtop.keys)};candidates=[]
        for parent in audit['candidates'][cid]:
            old=parent['cid'];parts=meta['alias_residue_maps'].get(old,{}).get('parts');candidate=dict(source=old,release_split=parent['split'],exact_alias=parts is not None)
            if parts is None:candidate['failure']='PDB match without verified source alias';candidates.append(candidate);continue
            entry=SOURCE/'pretraining/pinder-pkai-v1/entries'/old;oldtop=load_topology(_read_cif_gz(entry/'AB.cif.gz'),gap_policy='cap',freeze_disulfides=True)
            original={(str(a),int(b),''):(str(c),int(d),str(e).strip()) for a,b,c,d,e in read(entry/'map_AB.json')}
            alias={tuple(r['original']):(role,tuple(r['output'])) for role,rr in parts.items() for r in rr};maps={};counts={};errors={}
            for spec in parent['required_units']:
                h=audit['units'][spec['id']];m=h['metadata'];selected=m['source']['canonical_residue_ids'];mapped=[];role_count=Counter();rms=[]
                for i in selected:
                    oldkey=key(oldtop.keys[i]);options=[]
                    # Canonical topology keys are author IDs, whereas map_AB's
                    # first two columns are the separately renumbered fragments.
                    for orig in [oldkey,original.get(oldkey)]:
                        hit=alias.get(orig)
                        if not hit or hit[1] not in newidx:continue
                        role,outkey=hit
                        if (spec['role']=='Ab') != (role in ['H','L']):continue
                        j=newidx[outkey];error=float(np.linalg.norm(oldtop.backbone[i,1]-newtop.backbone[j,1]));options.append((error,j,role))
                    if options:
                        error,j,role=min(options)
                        if error<=(.5 if spec['role']=='Ab' else .002):
                            mapped.append([i,j]);role_count[role]+=1;rms.append(error)
                maps[spec['role']]=mapped;counts[spec['role']]=dict(role_count);errors[spec['role']]=dict(mapped=len(mapped),max_CA_difference=max(rms,default=None))
                if spec['role']=='Ab':candidate.update(unit=spec['id'],source_chains=m['source_chain_labels'],domains=m['antibody_domain_types'],source_residues=len(selected))
            ab=counts.get('Ab',{});joint=ab.get('H',0)>0 and ab.get('L',0)>0
            candidate.update(mapped_counts=counts,coordinate_checks=errors,canonical_maps=maps,joint_HL=joint)
            candidate['failure']=None if joint else ('missing_light_surface' if ab.get('H',0)>0 else 'missing_heavy_surface')
            candidates.append(candidate)
        good=[r for r in candidates if r.get('joint_HL')]
        reason='mapped_joint_HL' if good else 'no_release_PDB' if not candidates else 'no_joint_HL_surface'
        result.append(dict(id=cid,pdb=cid[:4],status=reason,Fv_residues=meta['observed_residues'],candidates=candidates))
    atomic_json(out/'fv-mapping.json',dict(records=result,counts=dict(Counter(r['status'] for r in result)),release_counts=dict(train=553,val=128),
        interpretation='Same PDB does not imply joint H+L surface. Source unit physical chain/domain evidence and canonical author-residue maps are checked; missing chains are never reconstructed or approximated by concatenating separately surfaced chains.'))
    print(json.dumps(dict(Fv_counts=Counter(r['status'] for r in result))),flush=True)


def prepare(root,out,store):
    inventory=read(root/'coverage-inventory.json');ids={r['id'] for r in inventory['val'] if r['covered']};tokens,tokenmeta=covered_tokens(root,ids)
    table=pr.ResidueTable(ROOT/'runtime');centremeta=read(root/'stage1b/residue-centred.json');ck={r['id']:r['key'] for r in centremeta['records']};centre_np=np.load(root/'stage1b/residue-centred.npz')
    arrays={};units=[];training=defaultdict(list);val=defaultdict(list)
    for info,regen in orientations(root):
        uid=info['id'];cid=info['cid'];cached=store.store.raw(uid);a=cached['arrays'];m=cached['metadata'];normal=a['normals'].astype(float);normal/=np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1e-12)
        unit=dict(x=a['vertices'].copy(),n=normal.astype(np.float32),desc=np.stack([regen['straight'],regen['flipped']],axis=1),owner=regen['owner'].copy())
        if info['split']=='train':training[cid].append(unit);continue
        assert cid in ids and np.array_equal(regen['owner'],a['canonical_residue_ids'][a['owner']])
        role=m['role'];r=table.row(cid);code=np.unique(pr.interaction_sides(r)[regen['owner']]);assert len(code)==1;code=int(code[0]);j=len(units)
        surface=(np.nan_to_num(r['rsa'][:,1],nan=0)>=.1)&(pr.interaction_sides(r)==code);rid=np.flatnonzero(surface);selected=centre_np[f'{ck[cid]}/vertex'][rid]
        assert np.all(selected>=0) and np.array_equal(unit['desc'][selected],centre_np[f'{ck[cid]}/target'][rid])
        dense=np.sort(np.random.default_rng([17,zlib.crc32(uid.encode())]).choice(len(unit['x']),min(512,len(unit['x'])),replace=False))
        for name,value in unit.items():arrays[f'{j}/{name}']=value
        arrays[f'{j}/primary_vertex']=selected.astype(np.int32);arrays[f'{j}/primary_rid']=rid.astype(np.int32);arrays[f'{j}/dense_vertex']=dense.astype(np.int32)
        arrays[f'{j}/aa']=tokens[cid]['aa'].argmax(1).astype(np.int32);arrays[f'{j}/rsa']=r['rsa'][:,1].astype(np.float32)
        units.append(dict(id=uid,cid=cid,key=j,role=role,side=code,vertices=len(unit['x']),primary=len(rid),dense=len(dense)))
        val[cid].append(j)
    with (out/'surfaces.npz').open('xb') as f:np.savez_compressed(f,**arrays)
    atomic_json(out/'surfaces.json',dict(units=units,records=dict(val),source=str(store.path),paired_source=str(root/'orientations'),primary='Residue-centred existing 12A patch lookup, same vertex in straight/flipped; vertex nearest exact deposited centroid from stage1b',dense='Uniform 512-vertex subsample per unit, fixed [17,CRC32(unit)] seed; no new descriptor computation',source_hashes={str(root/'stage1b/residue-centred.npz'):digest(root/'stage1b/residue-centred.npz')}))
    values=[];counts=[]
    for cid,units_ in sorted(training.items()):
        assert len(units_)==2
        a,b=units_;coo=cKDTree(a['x']).sparse_distance_matrix(cKDTree(b['x']),1.5,output_type='coo_matrix');i,j=coo.row,coo.col
        facing=np.sum(a['n'][i]*b['n'][j],axis=1)<-.5;i=i[facing];j=j[facing]
        sf=np.linalg.norm(a['desc'][i,0]-b['desc'][j,1],axis=1);fs=np.linalg.norm(b['desc'][j,0]-a['desc'][i,1],axis=1)
        values.extend([sf,fs]);counts.append(dict(id=cid,face_pairs=len(i)))
    distances=np.concatenate(values);sd=float(np.median(distances));assert sd>0 and np.isfinite(sd)
    atomic_json(out/'training-scale.json',dict(s_d=sd,s_g=2.,records=len(training),directional_true_facing_pairs=len(distances),distance_quantiles=np.quantile(distances,[0,.1,.5,.9,1]).tolist(),per_complex=counts,
        definition='Median directed straight/flipped descriptor distance in current pool-v6c TRAIN-covered records, cross-unit vertices <=1.5A and outward normals opposed by >120 degrees. Both directions pooled. Fixed before any validation scoring.'))
    print(json.dumps(dict(units=len(units),records=len(val),s_d=sd,training=len(training))),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['mapping','prepare']);p.add_argument('--root',required=True);p.add_argument('--out',required=True);a=p.parse_args();require_compute(threads=int(os.environ['SLURM_CPUS_PER_TASK']),allow_comp1400=True)
    root,out=Path(a.root),Path(a.out);store=MaSIFStore(read(root/'coverage-inventory.json')['source']);globals()[a.phase](root,out,store);store.close()
