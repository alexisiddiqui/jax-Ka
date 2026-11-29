"""Verify immutable sources, the complete fixed grid, and exact existing patch lookups."""
import argparse,ast,csv,io,json,os,re,subprocess
from datetime import datetime
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from pkabench.runtime import atomic_json,digest,require_compute
from static_score import read
from masif_paper_runtime import verify as verify_paper


def main(out):
    root=out.parent;repo=Path(__file__).resolve().parents[5];before=read(root/'stage1b/checks.json');assert before['passed'];frozen={p:digest(p)==h for p,h in before['sources'].items()};assert all(frozen.values())
    old=read(root/'other-session-pins.json');other={p:digest(p)==h for p,h in old.items()};assert all(other.values())
    pins=read(out/'production-static-pins.json');production={p:digest(repo/p)==h for p,h in pins.items()};assert all(production.values())
    report=Path('/home/coulson/oc/lina4225/fv-units-inbox/edge-spectral/REPORT.md');assert report.read_bytes()==(out/'REPORT-before.md').read_bytes()
    meta=read(out/'surfaces.json');centres=read(root/'stage1b/residue-centred.json');ck={r['id']:r['key'] for r in centres['records']};count=0;duplicates=0;units=[]
    with np.load(out/'surfaces.npz') as a,np.load(root/'stage1b/residue-centred.npz') as b:
        for row in meta['units']:
            k=row['key'];c=ck[row['cid']];v=a[f'{k}/primary_vertex'];rid=a[f'{k}/primary_rid'];x=a[f'{k}/x'];n=a[f'{k}/n'];target=b[f'{c}/target'][rid];selected=a[f'{k}/desc'][v]
            assert np.array_equal(target,selected) and np.array_equal(v,b[f'{c}/vertex'][rid]);centroid=b[f'{c}/centroid'][rid];dist=cKDTree(x).query(centroid)[0];assert np.allclose(np.linalg.norm(x[v]-centroid,axis=1),dist,atol=1e-6)
            assert np.allclose(np.linalg.norm(n,axis=1),1,atol=1e-6);assert np.isfinite(x).all() and np.isfinite(n).all();count+=len(v);dup=len(v)-len(np.unique(v));duplicates+=dup;units.append(dict(id=row['id'],centres=len(v),duplicate_vertices=dup))
    assert count==11593 and len(units)==90
    paired_units=0;paired_vertices=0;unitkeys={r['id']:r['key'] for r in meta['units']}
    with np.load(out/'surfaces.npz') as a:
        for task in range(32):
            path=root/'orientations'/f'part-{task:03d}';rows=read(path.with_suffix('.json'))['records']
            selected=[r for r in rows if r['id'] in unitkeys]
            if not selected:continue
            with np.load(path.with_suffix('.npz')) as source:
                for r in selected:
                    k=unitkeys[r['id']];j=r['key'];desc=a[f'{k}/desc'];assert np.array_equal(desc[:,0],source[f'{j}/straight']) and np.array_equal(desc[:,1],source[f'{j}/flipped']);assert np.array_equal(a[f'{k}/owner'],source[f'{j}/owner']);paired_units+=1;paired_vertices+=len(desc)
    assert paired_units==90
    model=Path('/home/coulson/oc/lina4225/fv-units-inbox/edge-spectral/p6c-control');model_info=read(model/'model.json');assert digest(model/'params.npz')==model_info['params_sha256']==read(out/'model-inputs.json')['checkpoint_sha256']
    role_parity=read(out/'known-role-parity.json');assert role_parity['all_match'] and role_parity['count']==38
    roles={}
    for row in meta['units']:roles.setdefault(row['cid'],{})[row['role']]=row['key']
    crystal=[]
    with np.load(out/'model-inputs.npz') as a:
        for cid,r in sorted(roles.items()):
            ab=a[f"{r['Ab']}/CA"];ag=a[f"{r['Ag']}/CA"];d=cKDTree(ag).query(ab)[0];crystal.append(dict(id=cid,min_CA_distance=float(d.min()),clash=bool(np.any(d<2.5)),CA_clash_fraction=float(np.mean(d<2.5))))
    mapping=read(out/'fv-mapping.json');assert mapping['counts']==dict(no_joint_HL_surface=66,no_release_PDB=1)
    with (out/'fv-mapping.tsv').open('w') as f:
        w=csv.writer(f,delimiter='\t');w.writerow(['Fv_id','status','source_id','Ab_unit','source_chains','domains','Fv_H','Fv_L','Fv_Ag','mapped_H','mapped_L','mapped_Ag','max_Ab_CA_error','max_Ag_CA_error','failure'])
        for r in mapping['records']:
            for c in r['candidates'] or [{}]:
                m=c.get('mapped_counts',{});errors=c.get('coordinate_checks',{});w.writerow([r['id'],r['status'],c.get('source'),c.get('unit'),','.join(c.get('source_chains',[])),','.join(c.get('domains',[])),*[r['Fv_residues'][k] for k in ['H','L','Ag']],m.get('Ab',{}).get('H',0),m.get('Ab',{}).get('L',0),m.get('Ag',{}).get('Ag',0),errors.get('Ab',{}).get('max_CA_difference'),errors.get('Ag',{}).get('max_CA_difference'),c.get('failure')])
    grid={};evaluation=[]
    for panel,methods,candidates in [('primary',180,10),('dense',72,4)]:
        x=read(out/f'collected-{panel}.json');assert x['complete'] and x['rows']==methods*3*2062 and len(x['ids'])==45 and len(x['methods'])==methods
        files=sorted((out/'evaluations').glob(panel+'-*.json'));assert len(files)==candidates
        for p in files:
            r=read(p);assert r['bootstrap_replicates']==2000 and len(r['interface'])==36 and len(r['ranking'])==600
            for row in r['ranking']:
                for control in ['real','shuffle','geometry','p6c']:assert all(np.isfinite([row[control]['value'],*row[control]['ci95']]))
                for value in row['delta'].values():assert np.isfinite([value['value'],*value['ci95']]).all()
            evaluation.append(dict(path=str(p),sha256=digest(p)))
        grid[panel]=dict(rows=x['rows'],methods=methods,candidates=candidates,pairs=len(x['pairs']),eigen_residual_quantiles=x['residual_quantiles'])
    log=next(out.glob('final-tests-*.log'));assert re.search(r'13 passed',log.read_text()),log.read_text()
    result_log=next(out.glob('results-test-*.log'));assert re.search(r'1 passed',result_log.read_text()),result_log.read_text()
    parity=read(out/'head-parity.json');assert parity['max_abs_error']<2e-5 and all(parity['mutual_candidate_identity'].values())
    syntax=[]
    for p in list((repo/'experiments/4_backbone/scripts/edge-spectral/v1').glob('static_*.py'))+[repo/'tests/test_static_geometry.py',repo/'tests/test_static_spectral.py',repo/'tests/test_static_results.py']:ast.parse(p.read_text());syntax.append(str(p))
    paper=verify_paper(Path('/home/coulson/oc/lina4225/_runtime/jax-Ka/anm-pilot-v1/masif-paper-runtime-v1'))
    raw=subprocess.check_output(['sacct','-j','809920,809921','--parsable2','--format=JobID,State,ElapsedRaw,AllocCPUS,ReqMem,ReqTRES,Start,End,MaxRSS'],text=True);(out/'accounting.tsv').write_text(raw);accounting={}
    jobs=list(csv.DictReader(io.StringIO(raw),delimiter='|'))
    for panel,array in [('primary','809920'),('dense','809921')]:
        rows=[r for r in jobs if r['JobID'].startswith(array+'_') and '.' not in r['JobID']];assert len(rows)==128 and all(r['State']=='COMPLETED' and 'gpu' not in r['ReqTRES'] for r in rows)
        for r in rows:
            tres=dict(kv.split('=',1) for kv in r['ReqTRES'].split(','));memory=re.fullmatch(r'([0-9.]+)([MG])',tres['mem']);assert memory
            gib=float(memory[1])/(1024 if memory[2]=='M' else 1);assert gib/int(tres['cpu'])==2
        rss=[float(r['MaxRSS'][:-1])/1024 for r in jobs if r['JobID'].startswith(array+'_') and r['JobID'].endswith('.batch') and r['MaxRSS'].endswith('K')]
        start=min(datetime.fromisoformat(r['Start']) for r in rows);end=max(datetime.fromisoformat(r['End']) for r in rows)
        accounting[panel]=dict(tasks=len(rows),allocated_CPU_hours=sum(int(r['ElapsedRaw'])*int(r['AllocCPUS']) for r in rows)/3600,allocation_span_minutes=(end-start).total_seconds()/60,max_RSS_MiB=max(rss),mem_per_cpu='2G',GPU_requested=False)
    atomic_json(out/'accounting.json',accounting)
    # The compute nodes have no Git binary; the login host packages this read-only source diff.
    assert (out/'edge-static.diff').is_file()
    paths=[out/n for n in ['surfaces.json','surfaces.npz','model-inputs.json','model-inputs.npz','gate-plan.json','training-scale.json','fv-mapping.json','REPORT-before.md','BRIEF-amendment2.md','head-parity.json','edge-static.diff','release-index-audit.json','known-role-parity.json','accounting.json']]
    atomic_json(out/'checks.json',dict(passed=True,grid=grid,tests=dict(passed=14,log=str(log),statistics_log=str(result_log)),head_parity=parity,exact_existing_descriptor_lookups=count,nearest_centres=count,duplicate_primary_vertices=duplicates,full_paired_units_checked=paired_units,full_paired_vertices_checked=paired_vertices,frozen_model_params_sha256=model_info['params_sha256'],known_role_parity=role_parity,unit_checks=units,native_identity_pose_clash_checks=crystal,whole_Fv_usable=0,whole_Fv_PDB_matches=66,whole_Fv_records=67,earlier_stage_sources_unchanged=frozen,production_files_unchanged=production,original_quartet_session_unchanged=other,frozen_paper_files_verified=len(paper['files']),source_syntax_checked=syntax,evaluations=evaluation,source_hashes={str(p):digest(p) for p in paths}))
    print(json.dumps(dict(passed=True,grid=grid,centres=count,duplicate_vertices=duplicates)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args();require_compute(threads=int(os.environ['SLURM_CPUS_PER_TASK']),allow_comp1400=True);main(Path(a.out))
