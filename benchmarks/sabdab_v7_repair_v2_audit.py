"""Independent byte reuse/protection receipts and outcome tables for repair v2."""
import collections,hashlib,json,os,subprocess,sys
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from pkabench.runtime import require_compute,atomic_json,digest
from pkatrain.augmentation_store import AugmentationStore
from pkatrain.production_graphs import ProductionStore
from sabdab_v7_repair_v2_finalize import ROOT,V1,OLD,AUDIT,read,TierStore
from sabdab_v7_repair_finalize import write_rows



def canonicalize_native_provenance(store):
    """The shared v1 writer expects canonical IDs; native frames use author IDs."""
    path=ROOT/'provenance/residues.parquet';receipt=ROOT/'native-provenance-verification.json'
    if receipt.exists() and read(receipt).get('parquet_sha256')==digest(path):return
    mappings={}
    for row in store.rows:
        if row['summary']['repair_tier']!='native':continue
        md=store.raw(row['id'])['metadata']
        mappings[row['id']]={(r['chain'],r['number'],r['insertion']):int(r['source_label_position']) for r in md['structure']['residue_map']}
    if not any(number!=pos or code for mm in mappings.values() for (chain,number,code),pos in mm.items()):
        atomic_json(ROOT/'native-provenance-verification.json',dict(status='passed',canonicalized_rows=0,parquet_sha256=digest(path)));return
    path=ROOT/'provenance/residues.parquet';pending=path.with_name('residues.canonical.pending.parquet');reader=pq.ParquetFile(path);changed=0
    with pq.ParquetWriter(pending,reader.schema_arrow,compression='zstd') as writer:
        for batch in reader.iter_batches(batch_size=32768):
            table=pa.Table.from_batches([batch]);uids=table['unit_id'].to_pylist()
            relevant=[i for i,u in enumerate(uids) if u in mappings]
            if relevant:
                positions=table['source_label_position'].to_pylist();codes=table['icode'].to_pylist();chains=table['chain'].to_pylist()
                for i in relevant:
                    position=mappings[uids[i]][chains[i],positions[i],codes[i]]
                    changed+=position!=positions[i] or codes[i]!=''
                    positions[i]=position;codes[i]=''
                index=table.schema.get_field_index('source_label_position');table=table.set_column(index,table.schema.field(index),pa.array(positions,type=pa.int32()))
                index=table.schema.get_field_index('icode');table=table.set_column(index,table.schema.field(index),pa.array(codes,type=pa.string()))
            writer.write_table(table)
    os.replace(pending,path)
    atomic_json(ROOT/'native-provenance-verification.json',dict(status='passed',canonicalized_rows=changed,parquet_sha256=digest(path),definition='Canonical source sequence positions; original author mappings remain byte-identical in native prepared frames'))


def run():
    require_compute(threads=2)
    assert read(ROOT/'semantic-verification.json')['status']=='passed'
    assert read(ROOT/'loader-check.json')['status']=='passed'
    assert read(ROOT/'native-preservation.json')['status']=='passed'
    assert read(ROOT/'validation-summary.json')['maximum_replay_difference']==0
    for path,expected in read(ROOT/'input-pins.json').items():assert digest(path)==expected,'input pin changed: '+path
    snap=read(ROOT/'v1-immutable-snapshot.json');changed=[]
    current={str(p.relative_to(V1)):dict(size=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns) for p in V1.rglob('*') if p.is_file()}
    assert current==snap,'v1 artifact tree changed'
    v1source=read(V1/'source-inputs.json')
    for p,expected in v1source['code'].items():assert digest(p)==expected,'v1 source changed: '+p
    protected=read(V1/'protected-inputs.json');checks=[]
    for p,expected in protected.items():
        if '/jax-Ka-v7-quartet/' in p:continue # Concurrent owner may append there.
        assert digest(p)==expected,'protected native input changed: '+p;checks.append(p)
    atomic_json(ROOT/'protected-verification.json',dict(status='passed',v1_files_unchanged=len(snap),v1_source_files_unchanged=len(v1source['code']),native_input_files_unchanged=len(checks),writes_scoped_to='repair worktree, repair-v2 runtime, single report append'))
    store=TierStore(ROOT/'build-packed');sel=pq.read_table(ROOT/'tier-selection.parquet').to_pylist();graphs=ProductionStore(ROOT/'graphs/training/gqt-production-v2/sabdab/store-v2')
    canonicalize_native_provenance(store)
    graph_receipt=pq.read_table(ROOT/'graph-reuse.parquet').to_pylist()
    manifest_rows=read(ROOT/'graphs/training/gqt-production-v2/sabdab/manifest-v1.json')['records']
    assert all(r['teacher_frame_sha256']==store.by_id['sabdab:'+r['id']]['sha256'] for r in manifest_rows)
    for r in sel:assert r['source_frame_sha256']==r['selected_frame_sha256']==store.by_id[r['unit_id']]['sha256']
    for r in graph_receipt:
        cid=r['unit_id'].split(':',1)[1];i=graphs.by_id[cid];a,b=int(graphs.offsets[i]),int(graphs.offsets[i+1]);actual=hashlib.sha256(os.pread(graphs.fd,b-a,a)).hexdigest()
        assert actual==r['selected_blob_sha256']
        if r['action']=='reuse_exact':assert actual==r['source_blob_sha256']
    native_prepared=AugmentationStore(ROOT/'native-prepared');original_prepared=AugmentationStore(AUDIT/'sabdab/prepared')
    for r in native_prepared.rows:assert r['sha256']==original_prepared.by_id[r['id']]['sha256']
    reuse=dict(selected_frames=len(sel),frames_reused_from_v1=sum(r['repair_origin']=='v1_success' for r in sel),native_frames_byte_identical=len(native_prepared.rows),
        graphs_total=len(graph_receipt),graphs_reused_exact=sum(r['action']=='reuse_exact' for r in graph_receipt),graphs_new=sum(r['action']=='new_graph' for r in graph_receipt),
        graphs_reused_by_tier=dict(collections.Counter(r['repair_tier'] for r in graph_receipt if r['action']=='reuse_exact')))
    assert reuse['frames_reused_from_v1']==5316
    atomic_json(ROOT/'reuse-verification.json',dict(status='passed',**reuse))
    from sabdab_v7_ownership import select_representatives
    proofs=pq.read_table(ROOT/'duplicate-pair-checks.parquet').to_pylist()
    holds={r['unit_id'] for r in read(AUDIT/'scope-holds.json')['records']}
    qualified={r['id'] for r in store.rows if r['summary']['status']=='qualified' and r['id'] not in holds}
    decisions=select_representatives(qualified,proofs)
    recorded={r['unit_id']:r for r in pq.read_table(ROOT/'duplicate-membership.parquet').to_pylist()}
    assert all(recorded[uid]==decision for uid,decision in decisions.items())
    assert {u for u,d in recorded.items() if d['membership_action']=='include_native'}=={u for u,d in decisions.items() if d['membership_action']=='include_native'}
    atomic_json(ROOT/'membership-verification.json',dict(status='passed',qualified=len(qualified),proofs=len(proofs),representatives=sum(d['membership_action']=='include_native' for d in decisions.values()),complete_link_recomputed=True))
    previous=pq.read_table(OLD/'pools-v2/membership.parquet').to_pylist();new=pq.read_table(ROOT/'pool-v7-repair-v2/membership.parquet').to_pylist()
    for source in ['pinder','pkpdb']:
        assert [r for r in previous if r['source']==source]==[r for r in new if r['source']==source]
        for suffix in ['', '-val']:assert digest(OLD/'pools-v2'/(source+suffix+'.tsv'))==digest(ROOT/'pool-v7-repair-v2'/(source+suffix+'.tsv'))
        assert digest(OLD/'candidate-manifests-v2'/(source+'.json'))==digest(ROOT/'pool-v7-repair-v2'/(source+'-manifest.json'))
    attempts=[json.loads(r['result_json']) for r in pq.read_table(ROOT/'tier-attempts.parquet').to_pylist()];attempt_rows=[];reasons=collections.Counter();terminal=collections.Counter();internal=collections.Counter()
    nativev1=AugmentationStore(V1/'build-packed')
    geometry_ids={r['id'] for r in nativev1.rows if 'Filled-gap peptide geometry failed' in r['summary'].get('error','')}
    census=pq.read_table(ROOT/'gap-failure-census.parquet').to_pylist();kinds=collections.defaultdict(set)
    for r in census:kinds[r['unit_id']].add(r['gap_kind'])
    for a in attempts:
        reason=a.get('error','');category='passed' if a['eligible'] else 'qualification_regression' if a['status']!='failed' else reason.split(':',1)[0]
        reasons[a['tier'],category]+=1
        if a['tier']=='full' and a['unit_id'] in geometry_ids:
            hasinternal='internal_gap' in kinds[a['unit_id']];(internal if hasinternal else terminal)[category]+=1
        qc=a.get('qc') or {};bad=collections.Counter()
        for p in qc.get('filled_gap_peptides',[]):
            if not 1.15<=p['CN_A']<=1.55:bad['C_N_distance']+=1
            if not 95<=p['CA_C_N_deg']<=145 or not 95<=p['C_N_CA_deg']<=145:bad['bond_angle']+=1
            if not (abs(p['omega_deg'])>=150 or p['next_residue']=='PRO' and abs(p['omega_deg'])<=30):bad['omega']+=1
        attempt_rows.append(dict(unit_id=a['unit_id'],repair_tier=a['tier'],status=a['status'],eligible=a['eligible'],error=a.get('error'),
            terminal_only='internal_gap' not in kinds[a['unit_id']],bad_peptide_rules_json=json.dumps(dict(bad),sort_keys=True),observed_heavy_rmsd_A=qc.get('observed_heavy_rmsd_A'),flanking_residue_rmsd_A=qc.get('flanking_residue_rmsd_A'),released_backbone_atoms=qc.get('released_backbone_atoms')))
    assert sum(internal.values())+sum(terminal.values())==2059
    write_rows(ROOT/'attempt-outcomes.parquet',attempt_rows)
    member={r['unit_id'] for r in new if r['source']=='sabdab'};tierrole=collections.Counter();qc=[]
    for r in store.rows:
        if r['id'] in member:tierrole[r['summary']['repair_tier'],r['summary']['operational_role']]+=1
        if r['summary']['repair_tier']!='native':qc.append(r['summary'].get('qc',{}))
    assert all(q.get('openmm_version','8.3.1')=='8.3.1' and q.get('pdbfixer_version','1.12.0')=='1.12.0' for q in qc)
    def quantiles(key):
        vv=[r[key] for r in qc if key in r and (key!='flanking_residue_rmsd_A' or r.get('released_backbone_atoms',0)>0)]
        return np.quantile(vv,[0,.5,.95,1]).tolist() if vv else []
    cn=[r['pre_relax_observed_flank_CN_A'] for r in census if r['pre_relax_observed_flank_CN_A'] is not None]
    atomic_json(ROOT/'outcome-summary.json',dict(geometry_failure_records=len(geometry_ids),gap_census_records=len({r['unit_id'] for r in census}),gap_census_rows=len(census),
        gap_counts_by_kind=dict(collections.Counter(r['gap_kind'] for r in census)),observed_pre_relax_flank_CN_quantiles_A=np.quantile(cn,[0,.5,.95,1]).tolist(),
        full_rescue_internal_or_mixed_outcomes=dict(internal),full_rescue_terminal_only_outcomes=dict(terminal),
        attempt_outcomes=[dict(tier=t,category=c,n=n) for (t,c),n in sorted(reasons.items())],
        admitted_tier_role=[dict(repair_tier=t,operational_role=role,n=n) for (t,role),n in sorted(tierrole.items())],
        observed_heavy_rmsd_quantiles_A=quantiles('observed_heavy_rmsd_A'),flanking_residue_rmsd_quantiles_A=quantiles('flanking_residue_rmsd_A'),
        selected_physical_records=sum('clashes_native' in q for q in qc),
        added_heavy_atoms=sum(q.get('new_heavy_atoms',0) for q in qc),
        modelled_short_gap_residues=sum(d['length'] for q in qc for d in q.get('filled_gaps',[])),
        selected_clash_totals={stage:{name:sum(q.get(stage,{}).get(name,0) for q in qc) for name in ['heavy_lt2_A','heavy_lt1p2_A']} for stage in ['clashes_native','clashes_completed','clashes_relaxed']},release_active=False))

def package():
    # Repository/source and filesystem metadata only; git is on the login host.
    for name in ['semantic-verification.json','loader-check.json','native-preservation.json','reuse-verification.json','membership-verification.json','protected-verification.json','native-provenance-verification.json']:
        assert read(ROOT/name)['status']=='passed',name
    assert (ROOT/'outcome-summary.json').exists()
    # Record a reviewable source patch, without staging or committing.
    repo=Path.home()/'jax-Ka-sabdab-repair';branch=subprocess.check_output(['git','branch','--show-current'],cwd=repo,text=True).strip();assert branch=='sabdab-v7-repair'
    patch=subprocess.check_output(['git','diff','--binary'],cwd=repo)
    files=subprocess.check_output(['git','ls-files','--others','--exclude-standard','-z'],cwd=repo).decode().split('\0')
    for name in filter(None,files):
        p=subprocess.run(['git','diff','--no-index','--binary','--','/dev/null',name],cwd=repo,capture_output=True);assert p.returncode in (0,1);patch+=p.stdout
    (ROOT/'source.patch').write_bytes(patch)
    paths=[p for p in repo.rglob('sabdab*repair*v2*.py') if '.git' not in p.parts]+[repo/'src/pkatrain/production_loading.py',repo/'tests/test_sabdab_repair_v2.py',ROOT/'rescue-protocol.md']
    atomic_json(ROOT/'source-inputs.json',dict(branch=branch,base=subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip(),
        code={str(p):digest(p) for p in paths},brief_sha256=digest(Path.home()/'fv-units-inbox/edge-spectral/BRIEF-sabdab-repair-v2.md'),original_pins=read(V1/'source-inputs.json'),release_active=False))
    packed=[ROOT/'build-packed',ROOT/'native-prepared',ROOT/'graphs',ROOT/'pool-v7-repair-v2',ROOT/'provenance']
    files=[p for folder in packed for p in folder.rglob('*') if p.is_file() and p.name not in {'.writer.lock','checkpoint.json'}]
    files+=[ROOT/name for name in ['source.patch','source-inputs.json','rescue-protocol.md','tier-selection.parquet','native-preservation.json','reuse-verification.json','repair-summary.json','class-C-release.json','graph-reuse.parquet']]
    atomic_json(ROOT/'bundle-size.json',dict(bytes=sum(p.stat().st_size for p in files),files=len(files),file_list=[dict(path=str(p.relative_to(ROOT)),bytes=p.stat().st_size) for p in files],
        scope='Self-contained SAbDab coordinate/teacher frames, native fallback prepared frames, graphs, provenance, inactive pools, source patch and receipts. Existing PINDER/pKPDB graph stores remain shared prerequisites.',release_active=False))
    atomic_json(ROOT/'audit-summary.json',dict(status='passed',scientific_receipts_verified=True,packaging_host_has_git=True,release_active=False))
    print(read(ROOT/'reuse-verification.json'),flush=True)

if __name__=='__main__':
    if '--package-only' in sys.argv:package()
    else:run()
