"""Forecast only: no new MSMS/APBS, patches, descriptors, or structures."""
import argparse,io,json,os,struct
from pathlib import Path
import numpy as np
import zstandard
from pkabench.runtime import atomic_json,require_compute
from pkatrain.masif_store import MaSIFStore
from pkatrain import production_residue as pr
from diagnose import read,ROOT,rows


def header(store,uid):
    row=store.by_id[uid];n=min(row['bytes'],262144)
    while True:
        prefix=os.pread(store.fds[row['shard']],n,row['offset'])
        try:
            with zstandard.ZstdDecompressor().stream_reader(io.BytesIO(prefix)) as reader:
                magic=reader.read(14);assert magic[:6]==b'KAAR1\0';size=struct.unpack('<Q',magic[6:])[0];text=reader.read(size)
                if len(text)==size:return json.loads(text)
        except zstandard.ZstdError:
            if n==row['bytes']:raise
        if n==row['bytes']:raise ValueError('truncated metadata')
        n=min(row['bytes'],n*2)


def main(root,out):
    require_compute(threads=int(os.environ['SLURM_CPUS_PER_TASK']),allow_comp1400=True)
    root,out=Path(root),Path(out);store=MaSIFStore(read(root/'coverage-inventory.json')['source']);table=pr.ResidueTable(ROOT/'runtime');val=rows()
    fv=[r for r in val if r.get('unit')=='Fv'];hetero=sorted([r for r in val if r['stratum']=='hetero'],key=lambda r:(int(r['n_res']),r['id']))
    hetero=[hetero[i] for i in np.linspace(0,len(hetero)-1,100).round().astype(int)];wanted=[]
    for row in fv+hetero:
        r=table.row(row['id']);side=pr.interaction_sides(r);surface=np.nan_to_num(r['rsa'][:,1],nan=0)>=.1
        for code in [0,1]:wanted.append(dict(id=row['id'],side=code,cohort='Fv' if row.get('unit')=='Fv' else 'hetero',residues=int(np.sum(side==code)),centres=int(np.sum(surface&(side==code)))))
    uids=[r['id'] for r in read(out/'fidelity.json')['units']];other=[r['id'] for r in store.store.rows if r['id'] not in set(uids)]
    chosen=np.random.default_rng(17).choice(len(other),min(256,len(other)),replace=False);uids+=list(np.asarray(other)[chosen]);refs=[]
    for uid in uids:
        h=header(store.store,uid);m=h['metadata'];receipt=m['receipt'];times=receipt['timings'];n=h['arrays']['canonical_residue_ids']['shape'][0];v=h['arrays']['vertices']['shape'][0]
        if not n or not v:continue
        refs.append(dict(id=uid,residues=n,vertices=v,timings=times,bytes=store.store.by_id[uid]['bytes'],receipt_policy=receipt.get('surface_policy','unspecified')))
    for unit in wanted:
        near=sorted(refs,key=lambda r:abs(np.log(r['residues']/unit['residues'])))[:15];cost=[];dense=[];verts=[];mesh=[]
        for r in near:
            factor=unit['residues']/r['residues'];v=r['vertices']*factor;ratio=min(1,unit['centres']/v);times=r['timings']
            fixed=sum(float(t) for name,t in times.items() if name not in ['patches_s','inference_s','save_s','model_restore_s'])
            descriptors=float(times.get('patches_s',0))+2*float(times.get('inference_s',0))
            cost.append(factor*(fixed+ratio*descriptors));dense.append(factor*(fixed+descriptors));verts.append(v);mesh.append(v*72)
        unit['cpu_seconds_quantiles']=np.quantile(cost,[.1,.5,.9]).tolist();unit['dense_cpu_seconds_median']=float(np.median(dense));unit['estimated_vertices']=float(np.median(verts));unit['mesh_bytes_raw_estimate']=float(np.median(mesh))
    target_file=out/'residue-centred.npz';targets=read(out/'residue-centred.json')['summary'];bytes_per_target=target_file.stat().st_size/sum(r['lookups'] for r in targets.values())
    summary={}
    for cohort in ['Fv','hetero','all']:
        units=[r for r in wanted if cohort=='all' or r['cohort']==cohort];cpu=np.sum([r['cpu_seconds_quantiles'] for r in units],axis=0)/3600
        summary[cohort]=dict(complexes=67 if cohort=='Fv' else 100 if cohort=='hetero' else 167,units=len(units),centres=sum(u['centres'] for u in units),
            cpu_hours_p10_median_p90=cpu.tolist(),cpu_hours_with_25pct_reserve=(cpu*1.25).tolist(),target_bytes_estimate=bytes_per_target*sum(u['centres'] for u in units),mesh_bytes_raw_estimate=sum(u['mesh_bytes_raw_estimate'] for u in units))
    atomic_json(out/'cost-estimate.json',dict(summary=summary,units=wanted,references=refs,reference_count=len(refs),inodes_final_targets=8,inodes_with_retained_meshes=16,
        model='Nearest 15 successful cached units by residue count, per-unit 10/50/90% runtime quantiles scaled by residue-count ratio. Current full-mesh MATLAB geodesics retained; patch feature extraction scales by requested-centres/vertices; two orientations for inference. Sum of per-unit quantiles is a planning range, not a statistical CI. CPU-hours assume single-thread stages; source inference may be accelerated, so its scaled timing is only a small planning proxy. Add 25% retry/overhead reserve; Fv/multichain extrapolation unbenchmarked. No new surface or descriptor computation.',
        disk_model='Observed compressed residue-centre audit bytes per valid target (includes coordinate/index diagnostics); retained mesh budget 72 bytes/vertex uncompressed; no persistent polar patch tensors; target/index and optional mesh shards packed, each below 2GiB; temporary worker scratch and source coordinates not included',bytes_per_target=bytes_per_target))
    print(json.dumps(dict(summary=summary,reference_count=len(refs),example_timings=refs[0]['timings'])),flush=True);store.close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--out',required=True);a=p.parse_args();main(a.root,a.out)
