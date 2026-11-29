"""Join validation errors to both native/repaired usable interface query masks."""
import collections,json
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from pkabench.runtime import require_compute,atomic_json,digest
from pkatrain.augmentation_store import AugmentationStore
from sabdab_v7_repair_build import ROOT,read

require_compute(threads=2)
plan={s['unit_id']:s for s in read(ROOT/'validation-plan.json')['specs']}
native=AugmentationStore(ROOT/'validation-native-baselines');repaired=AugmentationStore(ROOT/'validation-packed');rows=[]
for row in repaired.rows:
    uid=row['id'];md=repaired.raw(uid)['metadata']
    if md['result']['status']=='failed':continue
    old=native.raw(uid)['metadata'];mask='train_mask' if plan[uid]['role']=='train' else 'eval_mask'
    def bykey(sites):return {(s['chain'],s['resnum'],s['icode'],s['group']):s for s in sites}
    a,b=bykey(old['sites']),bykey(md['sites'])
    for r in md['result']['validation_errors']:
        key=(r['chain'],r['source_label_position'],'',r['group'])
        native_usable=bool(a[key][mask] and r['group']!='ARG');repair_usable=bool(b[key][mask] and r['group']!='ARG')
        rows.append(dict(unit_id=uid,operational_role=plan[uid]['role'],native_usable=native_usable,repaired_usable=repair_usable,
            qualified_interface=bool(r['interface'] and native_usable and repair_usable),**r))
pq.write_table(pa.Table.from_pylist(rows),ROOT/'validation-errors.parquet',compression='zstd')
summary=read(ROOT/'validation-summary.json');summary['table']=[r for r in summary['table'] if r['subset']!='qualified_interface']
groups=collections.defaultdict(list)
for r in rows:
    if r['qualified_interface']:groups[r['model'],r['state'],r['group'],r['category']].append(r)
for (model,state,group,category),rr in sorted(groups.items()):
    v=[r['abs_dpKa'] for r in rr]
    summary['table'].append(dict(model=model,state=state,group=group,category=category,subset='qualified_interface',n_sites=len(v),n_complexes=len({r['unit_id'] for r in rr}),
        mean=float(np.mean(v)),median=float(np.median(v)),p95=float(np.quantile(v,.95)),maximum=float(max(v))))
summary['validation_manifest_sha256']=digest(ROOT/'validation-packed/manifest.json')
summary['errors_parquet_sha256']=digest(ROOT/'validation-errors.parquet')
summary['qualified_interface_definition']='Native geometric interface AND usable native and repaired role mask; ARG excluded'
atomic_json(ROOT/'validation-summary.json',summary)
