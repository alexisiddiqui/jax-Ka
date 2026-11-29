"""Combine v1 successes with the fixed rescue; independently replay teacher errors."""
import collections,json
import numpy as np
from pkabench.runtime import require_compute,atomic_json,digest
from pkatrain.augmentation_store import AugmentationStore,ReleaseWriter
from pkabench.sabdab_repair import load_frame
from sabdab_v7_repair_build import read,validate_errors
from sabdab_v7_repair_finalize import write_rows
from sabdab_v7_repair_v2_finalize import ROOT,V1,copy_record


def run():
    require_compute(threads=2)
    base=AugmentationStore(V1/'validation-packed');native=AugmentationStore(V1/'validation-native-baselines')
    retry=[AugmentationStore(ROOT/'validation-rescue'/f'{i:03d}') for i in range(4)];lookup={r['id']:(s,r) for s in retry for r in s.rows}
    assert len(lookup)==98 and set(lookup)=={r['id'] for r in base.rows if r['summary']['status']=='failed'}
    path=ROOT/'validation-packed'
    if not (path/'manifest.json').exists():
        with ReleaseWriter(path,dict(protocol_sha256=digest(ROOT/'rescue-protocol.md'),base_manifest_sha256=digest(base.path/'manifest.json'),release_active=False),zstd_level=1) as writer:
            for row in base.rows:
                if row['id'] in writer.ids:continue
                source,new=lookup.get(row['id'],(base,row));copy_record(writer,source,new)
            writer.finish(expected_ids=base.by_id)
    store=AugmentationStore(path);plan={s['unit_id']:s for s in read(V1/'validation-plan.json')['specs']}
    rows=[];failures=[];replay=collections.Counter();maxerr=0.;lengths=collections.defaultdict(collections.Counter);rescued=0
    for row in store.rows:
        uid=row['id'];spec=plan[uid];md=store.raw(uid)['metadata'];result=md['result'];status=result['status'];lengths[(spec['gap_kind'],spec['gap_length'])][status]+=1
        if status=='failed':failures.append(result);continue
        rescued+=uid in lookup
        baseline=native.raw(uid);nm=baseline['metadata'];atoms,_=load_frame(baseline)
        fresh=validate_errors(nm['sites'],nm['labels'],md['sites'],md['labels'],atoms,result['corruption'])
        assert len(fresh)==len(result['validation_errors'])
        for a,b in zip(fresh,result['validation_errors']):
            assert a.keys()==b.keys()
            maxerr=max(maxerr,abs(a['abs_dpKa']-b['abs_dpKa']),abs(a['signed_dpKa']-b['signed_dpKa']))
            assert a==b
        replay['exact_native_teacher_error_replay']+=1
        mask='train_mask' if spec['role']=='train' else 'eval_mask'
        a={(s['chain'],s['resnum'],s['icode'],s['group']):s for s in nm['sites']};b={(s['chain'],s['resnum'],s['icode'],s['group']):s for s in md['sites']}
        for e in fresh:
            key=(e['chain'],e['source_label_position'],'',e['group']);nu=bool(a[key][mask] and e['group']!='ARG');ru=bool(b[key][mask] and e['group']!='ARG')
            rows.append(dict(unit_id=uid,operational_role=spec['role'],native_usable=nu,repaired_usable=ru,qualified_interface=bool(e['interface'] and nu and ru),**e))
    groups=collections.defaultdict(list)
    for r in rows:
        subsets=['all']+(['interface'] if r['interface'] else [])+(['qualified_interface'] if r['qualified_interface'] else [])
        for subset in subsets:groups[r['model'],r['state'],r['group'],r['category'],subset].append(r)
    table=[]
    for (model,state,group,category,subset),rr in sorted(groups.items()):
        v=[r['abs_dpKa'] for r in rr];table.append(dict(model=model,state=state,group=group,category=category,subset=subset,n_sites=len(v),n_complexes=len({r['unit_id'] for r in rr}),median=float(np.median(v)),p95=float(np.quantile(v,.95)),mean=float(np.mean(v)),maximum=float(max(v))))
    write_rows(ROOT/'validation-errors.parquet',rows);write_rows(ROOT/'validation-failures.parquet',[dict(unit_id=r['unit_id'],status=r['status'],error=r.get('error') or r.get('attempts',[{}])[-1].get('error'),result_json=json.dumps(r,sort_keys=True)) for r in failures])
    atomic_json(ROOT/'validation-summary.json',dict(attempted=len(store.rows),v1_successes_reused=105,rescue_attempted=98,rescue_successes=rescued,combined_successes=len(store.rows)-len(failures),failed=len(failures),table=table,
        by_deletion_length=[dict(kind=k[0],length=k[1],statuses=dict(v)) for k,v in lengths.items()],exact_native_error_replays=dict(replay),maximum_replay_difference=maxerr,release_active=False))
    print(dict(combined=len(store.rows)-len(failures),rescued=rescued,failed=len(failures)),flush=True)

if __name__=='__main__':run()
