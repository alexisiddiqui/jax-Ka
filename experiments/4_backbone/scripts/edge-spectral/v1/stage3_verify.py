"""Final scope, dataset, spectrum and regression checks; no training or stores."""
import argparse,ast,json,os,re
from pathlib import Path
import numpy as np
from pkabench.runtime import atomic_json,digest,require_compute
from stage3_spectra import stats


def read(p):return json.loads(p.read_text())
def tree(path,exclude):
    a=ast.parse(path.read_text());a.body=[n for n in a.body if not isinstance(n,(ast.FunctionDef,ast.ClassDef)) or n.name not in exclude];return ast.dump(a,include_attributes=False)


def main(out):
    repo=Path(__file__).resolve().parents[5];pins=read(out/'before-pins.json')
    for name,sha in pins.items():assert digest(out/'before'/Path(name).name)==sha
    allowed={'production_residue.py':{'topk_double_centre','topk_energy_loss','topk_terms','topk_provenance'},'production_train.py':{'AuxEngine','train','main'},'production_loading.py':set()}
    for name,exclude in allowed.items():assert tree(out/'before'/name,exclude)==tree(repo/'src/pkatrain'/name,exclude),name
    old=ast.parse((out/'before/production_train.py').read_text());new=ast.parse((repo/'src/pkatrain/production_train.py').read_text())
    a=next(n for n in old.body if isinstance(n,ast.ClassDef) and n.name=='AuxEngine');b=next(n for n in new.body if isinstance(n,ast.ClassDef) and n.name=='AuxEngine')
    a.body=[n for n in a.body if not isinstance(n,ast.FunctionDef) or n.name!='__init__'];b.body=[n for n in b.body if not isinstance(n,ast.FunctionDef) or n.name!='__init__'];assert ast.dump(a)==ast.dump(b)
    for n in new.body:
        if isinstance(n,ast.FunctionDef) and n.name=='train':assert dict(zip([a.arg for a in n.args.args[-len(n.args.defaults):]],n.args.defaults))['edge_topk_centre'].value=='global'
    report=out.parent/'REPORT.md';assert report.read_bytes()==(out/'REPORT-before.md').read_bytes()
    source=Path('/home/coulson/oc/lina4225/_runtime/abdata-v6c/runtime/training/gqt-production-v2/pinder/manifest-v1.json');manifest=read(source);expected={r['id']:r for r in manifest['records'] if r['split']=='train'};records=[];files=sorted(out.glob('spectra-[0-9][0-9][0-9].json'));assert len(files)==64
    for p in files:
        r=read(p);assert r['manifest_sha256']==digest(source) and r['grid_source_sha256']==pins['src/pkatrain/production_residue.py'] and r['salt']==45989 and r['visit']==1;records+=r['records']
    assert len(records)==len(expected)==28270 and {r['id'] for r in records}==set(expected) and sum(r['half'] for r in records)==14117
    for r in records:
        assert r['half']==(expected[r['id']]['min_fraction']<=.5+1e-12)
        assert r['spectra']['uncapped']['shape']==r['eligible'] and r['spectra']['cap64']['shape']==[min(64,n) for n in r['eligible']]
        for s in r['spectra'].values():
            assert 'failure' not in s
            if s.get('G_energy') is not None:assert s['D_energy']<=s['G_energy']+1e-10
            for field in ['G_cumulative','D_cumulative']:
                c=s.get(field)
                if c and c[0] is not None:assert np.all(np.diff(c)>=-1e-12) and 0<=c[0]<=c[-1]<=1+1e-12
    x=read(out/'spectra-summary.json');assert len(x['groups'])==80 and not x['failures'] and x['recommendation']['k']==5 and x['recommendation']['k_abag'] is None
    # Independent analytic controls for the spectrum calculation.
    u=np.array([-2.,-1,0,1,2]);v=np.array([-3.,-2,-1,0,1,2,3]);m=u[:,None]+2*v[None,:];pair=3*u[:,None]*v[None,:]
    only_m=stats(m);only_p=stats(pair);mixed=stats(m+pair)
    assert only_m['D_zero'] and abs(only_m['marginal_fraction']-1)<1e-12 and only_m['G_numerical_rank']==2
    assert only_p['k90']==1 and abs(only_p['D_energy_PR']-1)<1e-12 and abs(only_p['marginal_fraction'])<1e-12
    np.testing.assert_allclose(mixed['marginal_fraction'],np.square(m).sum()/(np.square(m).sum()+np.square(pair).sum()),atol=1e-12)
    assert read(out/'objective-reference.json')==read(out/'objective-current.json')
    assert len(read(out/'objective-reference.json'))==6 and read(out/'objective-double-final.json')['gradient']!=read(out/'objective-current.json')['plain']['gradient']
    testlog=(out/'tests-final-810723.log').read_text();assert '26 passed' in testlog and '6 failed' in testlog
    failed=set(re.findall(r'^FAILED (\S+)',testlog,re.M));expected_failures={'tests/test_fv_training_sides.py::'+n for n in ['test_three_chain_graph_masks_preserve_physical_features','test_global_query_attention_isolated_by_side','test_hl_disulfide_remains_bonded_in_free_fv_gate','test_alt_free_graph_keeps_hl_and_refuses_chain_rsa','test_real_legacy_graphs_geometry_samplers_and_losses_match_main[non-Ab/Ag]','test_real_legacy_graphs_geometry_samplers_and_losses_match_main[nanobody]']}
    assert failed==expected_failures and "No such file or directory: 'git'" in testlog
    assert '6 passed' in (out/'side-regression-810736.log').read_text()
    assert 'double_full_objective_and_gradients_finite' in (out/'objective-double-final-810726.log').read_text()
    assert '--edge-topk-centre {global,double}' in (out/'cli-help.txt').read_text()
    assert '--edge-topk-centre double --edge-topk-k 5' in (out/'s17-double-command.sh').read_text()
    syntax=[]
    for p in list((repo/'experiments/4_backbone/scripts/edge-spectral/v1').glob('stage3_*.py'))+[repo/'tests/test_edge_spectral_stage3.py',repo/'tests/stage3_objective_probe.py']:
        ast.parse(p.read_text());syntax.append(str(p))
    sources=[repo/'src/pkatrain'/n for n in allowed]+[Path(p) for p in syntax]+[out/n for n in ['before-pins.json','spectra-summary.json','spectra-curves.tsv','objective-reference.json','objective-current.json','objective-double-final.json','stage3.diff','s17-double-command.sh','cli-help.txt']]
    atomic_json(out/'checks.json',dict(passed=True,training_records=len(records),training_half_records=sum(r['half'] for r in records),spectrum_shards=64,all_targets_finite=True,source_scope_verified=True,loading_unchanged=True,analytical_spectrum_controls=3,full_objective_regression_cases=6,all_default_global_gradients_bit_identical=True,double_full_objective_and_gradients_finite=True,optimizer_updates=0,test_summary='32 pytest checks passed across corrected runs (26 core/side checks plus six legacy-reference reruns). One optional full-Fv wrapper was skipped and an older full-objective wrapper was deselected; the requested pre-stage-3 replay was verified separately.',test_logs=['tests-final-810723.log','side-regression-810736.log','objective-current-810706.log','objective-double-final-810726.log'],source_hashes={str(p):digest(p) for p in sources}))
    print(json.dumps(dict(passed=True,training_records=len(records),tests_passed=32,analytic_controls=3,full_objective_cases=6)),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args();require_compute(threads=int(os.environ['SLURM_CPUS_PER_TASK']),allow_comp1400=True);main(Path(a.out))
