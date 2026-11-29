"""Summarise all training spectra and choose k from training-only capped k90."""
import argparse,csv,json,os
from collections import Counter
from pathlib import Path
import numpy as np
from pkabench.runtime import atomic_json,require_compute


def q(values):
    values=[x for x in values if x is not None and np.isfinite(x)];return np.quantile(values,[.25,.5,.75]).tolist() if values else None


def summary(rows,mode):
    spectra=[r['spectra'][mode] for r in rows];finite=[r for r in spectra if 'failure' not in r];g=[s for s in finite if not s['G_zero']];d=[s for s in finite if not s['D_zero']]
    return dict(n=len(rows),failures=dict(Counter(s['failure'] for s in spectra if 'failure' in s)),G_nonzero=len(g),D_nonzero=len(d),marginal_fraction=q([s.get('marginal_fraction') for s in g]),k90=q([s['k90'] for s in d]),D_energy_PR=q([s['D_energy_PR'] for s in d]),D_singular_PR=q([s['D_singular_PR'] for s in d]),
        G_cumulative=[q([s['G_cumulative'][k] for s in g]) for k in range(16)],D_cumulative=[q([s['D_cumulative'][k] for s in d]) for k in range(16)],
        left_overlap_fraction=q([s['left_overlap_fraction'] for s in g]),right_overlap_fraction=q([s['right_overlap_fraction'] for s in g]),marginal_energy_captured_by_G4=q([s['marginal_energy_captured_by_G4'] for s in g]),
        left_angle_1=q([s['left_angles_deg'][0] for s in g]),left_angle_2=q([s['left_angles_deg'][1] for s in g if len(s['left_angles_deg'])>1]),right_angle_1=q([s['right_angles_deg'][0] for s in g]),right_angle_2=q([s['right_angles_deg'][1] for s in g if len(s['right_angles_deg'])>1]),
        covered_at_k={str(k):sum(s['D_numerical_rank']>=k for s in d)/max(len(rows),1) for k in range(1,65)})


def main(out):
    rows=[];paths=sorted(out.glob('spectra-[0-9][0-9][0-9].json'));assert len(paths)==64
    for p in paths:rows+=json.loads(p.read_text())['records']
    assert len(rows)==28270 and len({r['id'] for r in rows})==28270 and sum(r['half'] for r in rows)==14117
    results=[];classes=['abag_all','abag_fv','abag_other','hetero','homo']
    for cohort in ['half','all']:
        eligible=[r for r in rows if cohort=='all' or r['half']]
        for cls in classes:
            group=[r for r in eligible if r['cls']==cls or cls=='abag_all' and r['cls'].startswith('abag_')];bounds=np.quantile([r['interface_size'] for r in group],[1/3,2/3])
            for tertile in ['all','small','medium','large']:
                subset=group if tertile=='all' else [r for r in group if ('small' if r['interface_size']<=bounds[0] else 'medium' if r['interface_size']<=bounds[1] else 'large')==tertile]
                for mode in ['cap64','uncapped']:results.append(dict(cohort=cohort,cls=cls,tertile=tertile,mode=mode,interface_tertile_boundaries=bounds.tolist(),**summary(subset,mode)))
    nonabag=[r for r in rows if r['half'] and not r['cls'].startswith('abag_')];abag=[r for r in rows if r['half'] and r['cls'].startswith('abag_')]
    def median_k(records):return float(np.median([r['spectra']['cap64']['k90'] for r in records if r['spectra']['cap64'].get('k90') is not None]))
    common=median_k(nonabag);ab=median_k(abag);different=abs(common-ab)>=2 and max(common,ab)/max(min(common,ab),1)>=1.25;k=int(np.floor(common+.5));kab=int(np.floor(ab+.5)) if different else None
    recommendation=dict(k=k,k_abag=kab,centre='double',median_nonabag_k90=common,median_abag_k90=ab,material_difference=different,rule='Nearest integer to median training-half cap64 k90 (pooled hetero+homo); separate Ab/Ag k if medians differ by >=2 and >=25%. Larger k admits a larger prediction subspace; this is a 90%-target-energy reference, not a validation-tuned optimum.',nonabag_coverage=summary(nonabag,'cap64')['covered_at_k'][str(k)],abag_coverage=summary(abag,'cap64')['covered_at_k'][str(kab or k)])
    failures=[dict(id=r['id'],cls=r['cls'],mode=m,**s) for r in rows for m,s in r['spectra'].items() if 'failure' in s];fallbacks=sum(s.get('svd_fallbacks',0) for r in rows for s in r['spectra'].values())
    atomic_json(out/'spectra-summary.json',dict(groups=results,recommendation=recommendation,training_records=len(rows),half_records=sum(r['half'] for r in rows),classes=dict(Counter(r['cls'] for r in rows)),failures=failures,svd_fallbacks=fallbacks,interface_size_definition='Unique rows+columns incident to T>0 in uncapped crystal grid, before centring; class/cohort-specific tertiles with ties kept together',effective_rank_definition='energy PR=(sum sigma^2)^2/sum sigma^4; singular-value PR also recorded'))
    with (out/'spectra-curves.tsv').open('w') as f:
        w=csv.writer(f,delimiter='\t');w.writerow(['cohort','class','tertile','mode','N','k','G_q25','G_median','G_q75','D_q25','D_median','D_q75'])
        for r in results:
            for k in range(16):w.writerow([r['cohort'],r['cls'],r['tertile'],r['mode'],r['n'],k+1,*(r['G_cumulative'][k] or [None]*3),*(r['D_cumulative'][k] or [None]*3)])
    print(json.dumps(dict(recommendation=recommendation,failures=len(failures),svd_fallbacks=fallbacks,main=[{k:r[k] for k in ['cls','n','G_nonzero','D_nonzero','marginal_fraction','k90','D_energy_PR','left_overlap_fraction','right_overlap_fraction']} for r in results if r['cohort']=='half' and r['mode']=='cap64' and r['tertile']=='all'])),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args();require_compute(threads=int(os.environ['SLURM_CPUS_PER_TASK']),allow_comp1400=True);main(Path(a.out))
