"""Checks of complete paired validation, projection identities and frozen inputs."""
import argparse,ast,csv,io,json,os,re,subprocess
from collections import Counter
from pathlib import Path
import numpy as np
from pkabench.runtime import atomic_json,digest,require_compute
from stage4_predictions import METRICS,fingerprint

NAMES=['p6c-control','p6c-topkc026-s17','p6c-q03']


def read(p):return json.loads(p.read_text())
def stripped(path,names):
    tree=ast.parse(path.read_text());tree.body=[n for n in tree.body if not isinstance(n,(ast.FunctionDef,ast.ClassDef)) or n.name not in names];return ast.dump(tree,include_attributes=False)


def main(out):
    repo=Path(__file__).resolve().parents[5];pins=read(out/'before-pins.json');unchanged={}
    for rel,sha in pins.items():
        assert digest(out/'before'/Path(rel).name)==sha
        if rel.startswith('src/'):
            unchanged[rel]=digest(repo/rel)==sha;assert unchanged[rel]
    script=repo/'experiments/4_backbone/scripts/edge-spectral/v1'
    assert stripped(script/'stage3_spectra.py',{'centred_matrices','stats'})==stripped(out/'before/stage3_spectra.py',{'stats'})
    assert stripped(script/'infer.py',{'NativeInputs','edge_grid_function','main'})==stripped(out/'before/infer.py',{'main'})
    old=read(out/'models-before.json');models={};metadata={}
    for name in NAMES:
        info=old[name];path=Path(info['path']);assert digest(path/'params.npz')==info['params_sha256'] and digest(path/'model.json')==info['model_json_sha256']
        metadata[name]=read(path/'model.json');assert metadata[name]['protocol']['seed']==17 and metadata[name]['protocol']['counts']['pinder_val']==783
        model=read(out/f'{name}.json');assert model['model_sha256']==info['params_sha256'] and model['fingerprint']==fingerprint();assert len(model['records'])==783
        models[name]={r['id']:r for r in model['records']};assert len(models[name])==783
        with (out/f'{name}.tsv').open() as f:assert len(list(csv.DictReader(f,delimiter='\t')))==783
    assert metadata['p6c-control']['params_sha256']=='e6cf471275294f6e5353013e1f6e49aa0ad01d7fea09830ebc3e55f0b976d155'
    top=metadata['p6c-topkc026-s17']['protocol']['edge_topk'];assert top['k']==4 and top['weight']==.26 and top.get('centre','global')=='global'
    assert metadata['p6c-q03']['protocol']['quartet_rank']['weight']==.3
    manifest=read(Path('/home/coulson/oc/lina4225/_runtime/abdata-v6c/runtime/training/gqt-production-v2/pinder/manifest-v1.json'));expected={r['id']:r for r in manifest['records'] if r['split']=='val'};base=models['p6c-control'];assert set(base)==set(expected)
    classes=Counter(r['cls'] for r in base.values());assert dict(classes)==dict(abag_fv=67,abag_other=45,hetero=466,homo=205)
    error=0.;loss_error=0.;coverage={}
    for name,rows in models.items():
        assert set(rows)==set(base);coverage[name]={}
        for cid,r in rows.items():
            assert r['n']==expected[cid]['n'] and r['grid_sha256']==base[cid]['grid_sha256'] and r['m_T']==base[cid]['m_T'];assert r['global_covered'] and not r['global_energy_floor_active']
            for field in METRICS:
                if r[field] is not None:assert np.isfinite(r[field])
            assert 0<=r['m_S']<=1+1e-12 and 0<=r['m_T']<=1+1e-12
            assert -3e-5<=r['c_G4']<=1+3e-5 and r['c_G_M4']<=r['m_S']+3e-5 and r['c_G_D4']<=1-r['m_S']+3e-5
            assert abs(r['c_G_cross4'])<=2*np.sqrt(r['c_G_M4']*r['c_G_D4'])+3e-5
            error=max(error,r['decomposition_abs_error']);loss_error=max(loss_error,abs(r['c_G4']-r['global_loss_credit']));assert abs(r['c_G4']-r['global_loss_credit'])<3e-7
            assert r['D4_covered']==base[cid]['D4_covered'] and r['D5_covered']==base[cid]['D5_covered']
        for cls in classes:
            group=[r for r in rows.values() if r['cls']==cls];coverage[name][cls]=dict(N=len(group),D4=sum(r['c_D4'] is not None for r in group),D5=sum(r['c_D5'] is not None for r in group))
        summary=read(out/f'{name}.json')['summary']
        for cls,group in summary.items():
            for field,r in group['metrics'].items():
                if r['n']:
                    assert np.isfinite([r['median_model'],r['median_control'],r['delta_median'],*r['ci95_median'],r['delta_mean'],*r['ci95_mean']]).all()
            m=group['metrics'];assert abs(m['c_G4']['delta_mean']-sum(m[k]['delta_mean'] for k in ['c_G_M4','c_G_D4','c_G_cross4']))<3e-5
            if name=='p6c-topkc026-s17':
                assert m['m_S']['ci95_median'][1]<0 and m['c_G4']['ci95_median'][0]>0 and m['c_D4']['ci95_median'][0]>0 and m['c_D5']['ci95_median'][0]>0
    assert error<3e-5
    attr=read(out/'attribution.json')['models']['p6c-topkc026-s17']
    for cls,r in attr.items():
        if cls=='homo':assert r['dominance_contrast']['ci95_mean'][1]<0
        else:assert r['dominance_contrast']['ci95_mean'][0]>0
    pilot=read(out/'pilot.json');assert len(pilot['control_cache_parity'])==12;parity=max(r['max_abs_logit_error'] for r in pilot['control_cache_parity']);assert parity<5e-5
    assert '6 passed' in (out/'tests-810851.log').read_text() and '1 passed' in (out/'bootstrap-test-810898.log').read_text()
    assert read(out/'run-models.json')['reused']==NAMES
    assert not (out/'models/p6c-topkdk5c026-s17/params.npz').exists()
    assert (out.parent/'REPORT.md').read_bytes()==(out/'REPORT-before.md').read_bytes()
    jobs='810836,810851,810856,810891,810898,810908,810909';raw=subprocess.check_output(['sacct','-j',jobs,'--parsable2','--format=JobID,State,ElapsedRaw,AllocCPUS,ReqTRES,MaxRSS'],text=True);(out/'accounting.tsv').write_text(raw)
    for row in csv.DictReader(io.StringIO(raw),delimiter='|'):
        if '.' in row['JobID']:continue
        assert row['State']=='COMPLETED' and 'gpu' not in row['ReqTRES'];tres=dict(kv.split('=',1) for kv in row['ReqTRES'].split(','));m=re.fullmatch(r'([0-9.]+)([MG])',tres['mem']);assert m
        gib=float(m[1])/(1024 if m[2]=='M' else 1);assert gib/int(tres['cpu'])==2
    sources=[repo/rel for rel in pins]+list(script.glob('stage4_*.py'))+[repo/'tests/test_stage4_predictions.py',out/'models-before.json',out/'before-pins.json',out/'attribution.json',out/'stage4.diff',out/'add-double.sbatch']+[out/f'{n}.{ext}' for n in NAMES for ext in ['json','tsv']]
    for p in list(script.glob('stage4_*.py'))+[repo/'tests/test_stage4_predictions.py']:ast.parse(p.read_text())
    atomic_json(out/'checks.json',dict(passed=True,models=NAMES,validation_records=783,classes=dict(classes),coverage=coverage,production_modules_unchanged=unchanged,input_checkpoints_unchanged=True,all_grids_identical=True,control_cache_max_error=parity,max_decomposition_error=error,max_global_loss_roundtrip_error=loss_error,tests_passed=6,bootstrap_recheck_passed=True,cache_reuse_verified=True,future_double_model_available=False,all_jobs_CPU_only_mem_per_CPU='2G',source_hashes={str(p):digest(p) for p in sources}))
    print(json.dumps(dict(passed=True,records_per_model=783,tests=6,max_decomposition_error=error,control_cache_error=parity)),flush=True)

def stage4b(out):
    """Validate only the added arm, pinning all earlier inference/results."""
    b=out/'stage4b';pins=read(b/'before-pins.json');unchanged={}
    mutable={'REPORT.md','run-models.json','stage4_report.py','stage4_verify.py'}
    for filename,sha in pins.items():
        path=Path(filename)
        if path.name not in mutable:
            unchanged[filename]=digest(path)==sha;assert unchanged[filename],filename
    assert digest(b/'REPORT-before.md')==pins[str(out.parent/'REPORT.md')]
    assert (out.parent/'REPORT.md').read_bytes()==(b/'REPORT-before.md').read_bytes()
    name='p6c-topkdk5c026-s17';model=read(out/f'{name}.json');path=Path(model['path']);pin=read(b/'model-before.json')
    assert digest(path/'params.npz')==pin['params_sha256']==model['model_sha256']
    assert digest(path/'model.json')==pin['model_json_sha256']==model['model_json_sha256']
    metadata=read(path/'model.json');top=metadata['protocol']['edge_topk']
    assert top['centre']=='double' and top['k']==5 and top['weight']==.26 and top['cap']==64
    assert model['selected_epoch']==19 and model['seed']==17 and model['fingerprint']==fingerprint()
    base={r['id']:r for r in read(out/'p6c-control.json')['records']}
    rows={r['id']:r for r in model['records']};assert len(rows)==len(model['records'])==783 and set(rows)==set(base)
    with (out/f'{name}.tsv').open() as stream:assert len(list(csv.DictReader(stream,delimiter='\t')))==783
    errors=[];roundtrip=[]
    for cid,r in rows.items():
        c=base[cid]
        for key in ['cls','n','shape','grid_sha256','m_T','D4_covered','D5_covered']:
            assert r[key]==c[key],(cid,key)
        assert r['global_covered'] and not r['global_energy_floor_active']
        for field in METRICS:
            if r[field] is not None:assert np.isfinite(r[field])
        assert 0<=r['m_S']<=1+1e-12
        assert -3e-5<=r['c_G4']<=1+3e-5
        assert r['c_G_M4']<=r['m_S']+3e-5 and r['c_G_D4']<=1-r['m_S']+3e-5
        assert abs(r['c_G_cross4'])<=2*np.sqrt(r['c_G_M4']*r['c_G_D4'])+3e-5
        errors.append(r['decomposition_abs_error']);roundtrip.append(abs(r['c_G4']-r['global_loss_credit']))
    assert max(errors)<3e-5 and max(roundtrip)<3e-7
    comparisons=read(b/'comparisons.json');assert comparisons['model']==name and comparisons['reference']==NAMES[1]
    global_={r['id']:r for r in read(out/f'{NAMES[1]}.json')['records']}
    coverage={}
    for cls,group in model['summary'].items():
        records=[r for r in rows.values() if r['cls']==cls];coverage[cls]=dict(N=len(records),D4=sum(r['D4_covered'] for r in records),D5=sum(r['D5_covered'] for r in records))
        for field,v in group['metrics'].items():
            if v['n']:
                assert np.isfinite([v['median_model'],v['median_control'],v['delta_median'],*v['ci95_median'],v['delta_mean'],*v['ci95_mean']]).all()
                paired=[r for r in records if r[field] is not None and base[r['id']][field] is not None]
                assert v['n']==len(paired)
                np.testing.assert_allclose(v['delta_median'],np.median([r[field] for r in paired])-np.median([base[r['id']][field] for r in paired]),atol=1e-12)
            v2=comparisons['summary'][cls]['metrics'][field]
            paired=[r for r in records if r[field] is not None and global_[r['id']][field] is not None]
            assert v2['n']==len(paired)
            if paired:np.testing.assert_allclose(v2['delta_median'],np.median([r[field] for r in paired])-np.median([global_[r['id']][field] for r in paired]),atol=1e-12)
        m=group['metrics']
        assert abs(m['c_G4']['delta_mean']-sum(m[k]['delta_mean'] for k in ['c_G_M4','c_G_D4','c_G_cross4']))<3e-5
        # Report claims must follow the measured paired intervals.
        assert m['m_S']['ci95_median'][0]>0 and comparisons['summary'][cls]['metrics']['m_S']['ci95_median'][0]>0
        assert m['c_D4']['ci95_median'][0]>0 and m['c_D5']['ci95_median'][0]>0
        assert m['c_G_D4']['ci95_median'][1]<0
    assert model['summary']['abag_fv']['metrics']['rho_row']['ci95_median'][0]>0
    assert model['summary']['hetero']['metrics']['rho_row']['ci95_median'][1]<0
    attr=read(b/'attribution.json')['models'][name]
    for cls,v in attr.items():
        m=model['summary'][cls]['metrics']
        np.testing.assert_allclose(v['dominance_contrast']['delta_mean'],m['c_G_M4']['delta_mean']-m['c_G_D4']['delta_mean'],atol=1e-12)
    run=read(out/'run-models.json');assert run['reused']==NAMES and run['optimizer_updates']==0 and run['cpu_only']
    raw=subprocess.check_output(['sacct','-j','811333','--parsable2','--format=JobID,State,ElapsedRaw,AllocCPUS,ReqTRES,MaxRSS'],text=True);(b/'accounting.tsv').write_text(raw)
    for row in csv.DictReader(io.StringIO(raw),delimiter='|'):
        if '.' in row['JobID']:continue
        assert row['State']=='COMPLETED' and row['AllocCPUS']=='32' and 'gpu' not in row['ReqTRES']
        tres=dict(kv.split('=',1) for kv in row['ReqTRES'].split(','));assert tres['mem']=='64G'
    assert (b/'stage4b.diff').stat().st_size>0
    for filename in ['stage4_report.py','stage4_verify.py']:ast.parse(Path(__file__).with_name(filename).read_text())
    atomic_json(b/'checks.json',dict(passed=True,validation_records=783,coverage=coverage,
        previous_results_and_production_unchanged=unchanged,checkpoint_unchanged=True,grids_and_target_identical=True,
        max_decomposition_error=max(errors),max_global_loss_roundtrip_error=max(roundtrip),
        old_three_models_reused=True,report_prefix_unchanged=True,model_SHA256=model['model_sha256'],
        source_hashes={str(Path(__file__).with_name(n)):digest(Path(__file__).with_name(n)) for n in ['stage4_report.py','stage4_verify.py']}))
    print(json.dumps(dict(passed=True,records=783,coverage=coverage)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--stage4b',action='store_true');a=p.parse_args();require_compute(threads=int(os.environ['SLURM_CPUS_PER_TASK']),allow_comp1400=True)
    (stage4b if a.stage4b else main)(Path(a.out))
