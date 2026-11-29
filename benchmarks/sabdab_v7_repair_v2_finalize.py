"""Assemble byte-preserving v2 tiers, duplicate review, pools and new graphs."""
from __future__ import annotations
import argparse,collections,copy,hashlib,json,os,shutil,tempfile
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from pkabench.runtime import require_compute,atomic_json,digest
from pkatrain.augmentation_store import AugmentationStore,ReleaseWriter
from pkatrain import production_graphs as pg,production_loading as pl
from pkatrain.loading import BucketPolicy
from pkabench.sabdab_repair import atomkey,load_frame,positions_numbering
from sabdab_v7_repair_build import H,AUDIT,read
import sabdab_v7_repair_finalize as v1
V1=H/'_runtime/sabdab-v7-repair-v1';ROOT=H/'_runtime/sabdab-v7-repair-v2';OLD=v1.OLD
write_rows=v1.write_rows


def blob(store,row):
    b=os.pread(store.fds[row['shard']],row['bytes'],row['offset'])
    assert hashlib.sha256(b).hexdigest()==row['sha256']
    return b


def copy_record(writer,source,row,summary=None):
    """Copy compressed frame unchanged; index provenance is external to frame bytes."""
    b=blob(source,row)
    if writer.position and writer.position+len(b)>writer.shard_bytes:
        writer.checkpoint();writer.handle.close();writer.shard+=1;writer.position=0;writer._open();writer.checkpoint()
    new=dict(row,shard=writer._name(),offset=writer.position,summary=summary or row['summary'])
    writer.handle.write(b);writer.position+=len(b);writer.rows.append(new);writer.ids.add(row['id']);writer.since_checkpoint+=1
    if writer.since_checkpoint>=64:writer.checkpoint()
    return new


class TierStore(AugmentationStore):
    """Native frames stay byte-identical; join their immutable prepared frame on read."""
    def __init__(self,*a,**kw):
        super().__init__(*a,**kw);self.prepared=None
    def raw(self,uid):
        frame=super().raw(uid);summary=self.by_id[uid]['summary']
        if summary.get('repair_tier')!='native':return frame
        if self.prepared is None:self.prepared=AugmentationStore(ROOT/'native-prepared' if (ROOT/'native-prepared/manifest.json').exists() else AUDIT/'sabdab/prepared')
        prepared=self.prepared.raw(uid);pm=prepared['metadata'];md=frame['metadata']
        # Teacher frame contributes exactly original labels and masks. Prepared
        # frame contributes exactly original coordinates, evidence and side arrays.
        merged=dict(pm,**md);merged['result']=summary;merged['structure']=pm['structure']
        merged['label_structure_sha256']=pm['structure']['native_coordinate_sha256']
        merged['original_native_coordinate_sha256']=merged['label_structure_sha256']
        sites=copy.deepcopy(md.get('sites',pm['sites']))
        for s in sites:s.update(provenance='native',functional_atoms_rebuilt=False,modelled_residue=False)
        merged['sites']=sites
        atoms,_=load_frame(prepared)
        merged['residue_provenance']=[dict(chain=k[0],number=k[1],insertion=k[2],provenance='native',added_atoms=[]) for k in dict.fromkeys(atomkey(a)[:3] for a in atoms)]
        if 'true_termini' not in merged:merged['true_termini']=pm['result']['true_termini']
        if 'known_termini' not in merged:merged['known_termini']=pm['result']['known_termini']
        return dict(metadata=merged,arrays=dict(prepared['arrays'],**frame['arrays']))
    def close(self):
        if getattr(self,'prepared',None):self.prepared.close()
        super().close()


def assemble(shards=16):
    target=ROOT/'build-packed'
    if (target/'manifest.json').exists():return TierStore(target)
    base=AugmentationStore(V1/'build-packed');native=AugmentationStore(H/'_runtime/sabdab-v7-pkai-build-v1/full/labels');prepared=AugmentationStore(AUDIT/'sabdab/prepared')
    retries=[AugmentationStore(ROOT/'tier-attempts'/f'{i:03d}') for i in range(shards)]
    retry={r['id']:(s,r) for s in retries for r in s.rows};receipts=[];attempts=[]
    provenance=dict(policy='sabdab-v7-repair-v2',release_active=False,protocol_sha256=digest(ROOT/'rescue-protocol.md'),
        base_manifest_sha256=digest(base.path/'manifest.json'),native_teacher_manifest_sha256=digest(native.path/'manifest.json'),
        native_prepared_manifest_sha256=digest(prepared.path/'manifest.json'),retry_manifests={str(s.path):digest(s.path/'manifest.json') for s in retries})
    with ReleaseWriter(target,provenance,zstd_level=1) as writer:
        for old in base.rows:
            uid=old['id']
            if uid in writer.ids:continue
            source=base;row=old;tier='full';origin='v1_success'
            if uid in retry:
                source,row=retry[uid];res=row['summary'];attempts.extend(dict(a,unit_id=uid) for a in res.get('repair_attempts',res.get('attempts',[])))
                if res['status']=='native_fallback':
                    source=native if uid in native.by_id else prepared;row=source.by_id[uid];tier='native';origin='native_fallback'
                else:tier=res['repair_tier'];origin='v2_rescue' if tier=='full' else 'v2_sidechain_only'
            if tier=='native':
                ns=native.by_id[uid]['summary'] if uid in native.by_id else None
                ps=prepared.by_id[uid]['summary'];r=dict(ns or ps)
                r.update(unit_id=uid,status='qualified' if ns and ns['status']=='qualified' else 'over_model_capacity' if ps.get('n_res',0)>1536 else 'no_qualified_interface',
                    operational_role=ps['operational_role'],n_res=ps['n_res'],native_component=prepared.raw(uid)['metadata']['structure']['native_component'],
                    repair_needed=False,qc=dict(observed_heavy_rmsd_A=0.,new_heavy_atoms=0,unchanged=True))
            else:r=dict(row['summary'])
            r.update(repair_tier=tier,repair_origin=origin,source_frame_sha256=row['sha256'],source_store=str(source.path),release_active=False)
            new=copy_record(writer,source,row,r);assert new['sha256']==row['sha256']
            receipts.append(dict(unit_id=uid,repair_tier=tier,repair_origin=origin,source_store=str(source.path),source_frame_sha256=row['sha256'],selected_frame_sha256=new['sha256'],native_prepared_frame_sha256=prepared.by_id[uid]['sha256']))
        writer.finish(expected_ids=base.by_id)
    native_ids=[r['unit_id'] for r in receipts if r['repair_tier']=='native']
    native_path=ROOT/'native-prepared'
    if not (native_path/'manifest.json').exists():
        with ReleaseWriter(native_path,dict(original_prepared_manifest_sha256=digest(prepared.path/'manifest.json'),release_active=False),zstd_level=1) as writer:
            for uid in native_ids:
                if uid not in writer.ids:copy_record(writer,prepared,prepared.by_id[uid])
            writer.finish(expected_ids=native_ids)
    v1.write_rows(ROOT/'tier-selection.parquet',receipts);v1.write_rows(ROOT/'tier-attempts.parquet',[dict(unit_id=a['unit_id'],tier=a['tier'],eligible=a['eligible'],status=a['status'],error=a.get('error'),result_json=json.dumps(a,sort_keys=True)) for a in attempts])
    for s in retries+[base,native,prepared]:s.close()
    return TierStore(target)



ORIGINAL_REVIEW_PAIR=v1.review_pair

def review_pair_v2(pair):
    proof=ORIGINAL_REVIEW_PAIR(pair)
    if proof is None:return None
    # The new pool option is part of query-mask equivalence for duplicates.
    left,right=pair
    a,_,x,_,_,_,ra=v1.review_context(left)
    b,_,y,_,_,_,rb=v1.review_context(right)
    mapping={r['left']:r['right'] for r in proof['chain_map']}
    def signatures(md,ordinal,chain_map):
        out={}
        for site in md['sites']:
            c,n,_=ordinal[site['chain'],site['resnum'],site['icode']]
            excluded=site['functional_atoms_rebuilt'] or site['modelled_residue']
            out[chain_map.get(c,c),n,site['group']]=(site['train_mask'] and not excluded,site['eval_mask'] and not excluded)
        return out
    same=signatures(x,ra,mapping)==signatures(y,rb,{})
    proof['same_default_label_masks']=same
    proof['redundant_native_copy']=bool(proof['redundant_native_copy'] and same)
    return proof


def check_class_c(store):
    rows=[]
    for old in read(V1/'class-C-holds.json')['records']:
        uid=old['unit_id'];new=store.raw(uid)['metadata'];_,_,atoms,md,ren=__import__('sabdab_v7_repair_build').prepare_input(uid)
        sites={(s['chain'],s['resnum'],s['icode'],s['group']):s for s in new['sites']}
        protected=[(s['chain'],ren[s['chain'],s['resnum'],s['icode']],'',s['group']) for s in md['sites'] if s['gap_rule'] in ('near_long_gap','untested_long_gap')]
        assert all(not sites[k]['train_mask'] and not sites[k]['eval_mask'] for k in protected)
        assert not any(d['length']>(3 if d['kind']=='internal_gap' else 10) for d in new['result'].get('qc',{}).get('filled_gaps',[]))
        rows.append(dict(unit_id=uid,status=new['result']['status'],long_gap_exclusions_preserved=len(protected),membership_hold_released=True))
    atomic_json(ROOT/'class-C-release.json',dict(records=rows,release_active=False))


def graph_build(store,rows):
    selected=sorted([r for r in rows if r['source']=='sabdab'],key=lambda r:r['id'])
    out=pg.output(ROOT/'graphs','sabdab');out.mkdir(parents=True,exist_ok=True)
    previous={'full':read(V1/'graphs/training/gqt-production-v2/sabdab/manifest-v1.json'), 'native':read(OLD/'candidate-manifests-v2/sabdab.json')}
    cached={tier:pg.ProductionStore(m['store']) for tier,m in previous.items()}
    catalog={tier:{r['id']:r for r in read(Path(m['store'])/'records.json')} for tier,m in previous.items()}
    pins_old={tier:{r['id']:r for r in m['records']} for tier,m in previous.items()}
    positions={};records=[];pins={};receipt=[];fields=pg.FIELDS['pinder'];types=None
    with tempfile.TemporaryFile(dir='/tmp') as spool:
        todo=[]
        for row in selected:
            cid=row['id'];uid=row['unit_id'];summary=store.by_id[uid]['summary'];tier=summary['repair_tier']
            reusable=(tier=='native' or summary['repair_origin']=='v1_success') and tier in cached and cid in cached[tier].by_id
            if not reusable:todo.append(row);continue
            cache=cached[tier];i=cache.by_id[cid];start,stop=int(cache.offsets[i]),int(cache.offsets[i+1]);b=os.pread(cache.fd,stop-start,start)
            record=copy.deepcopy(catalog[tier][cid]);pin={k:copy.deepcopy(v) for k,v in pins_old[tier][cid].items() if k not in {'id','split','n','k','q','s','sk','component_id','min_fraction','w_burial_mean','w_interface_mean','train_sites','eval_sites'}};record['component_id']=row['group']
            types=cache.metadata['dtypes'];positions[cid]=(spool.tell(),len(b));spool.write(b);records.append(record);pins[cid]=pin
            receipt.append(dict(unit_id=uid,repair_tier=tier,action='reuse_exact',source_store=str(cache.path),source_blob_sha256=hashlib.sha256(b).hexdigest(),selected_blob_sha256=hashlib.sha256(b).hexdigest()))
        # Only newly repaired records and newly admitted former duplicates/class C need graphs.
        if todo:
            with ProcessPoolExecutor(16) as pool:
                iterator=iter(todo);pending=set()
                for _ in range(24):
                    row=next(iterator,None)
                    if row:pending.add(pool.submit(v1.graph_one,(row,str(store.path))))
                while pending:
                    done,pending=wait(pending,return_when=FIRST_COMPLETED)
                    for future in done:
                        record,tt,b,pin=future.result();cid=record['id'];uid='sabdab:'+cid
                        if types is not None:assert types==tt
                        types=tt;positions[cid]=(spool.tell(),len(b));spool.write(b);records.append(record);pins[cid]=pin
                        receipt.append(dict(unit_id=uid,repair_tier=store.by_id[uid]['summary']['repair_tier'],action='new_graph',source_blob_sha256=None,selected_blob_sha256=hashlib.sha256(b).hexdigest()))
                        atomic_json(ROOT/'graph-progress.json',dict(done=len(records),total=len(selected),new_graphs=len(todo)))
                        row=next(iterator,None)
                        if row:pending.add(pool.submit(v1.graph_one,(row,str(store.path))))
        for row in selected:
            cid=row['id'];pin=pins[cid];md=store.raw(row['unit_id'])['metadata'];mask='train_mask' if row['operational_role']=='train' else 'eval_mask'
            sites=[s for s in md['sites'] if s[mask]]
            pin.update(biological_side_by_chain=md['structure']['side_by_chain'],repair_tier=store.by_id[row['unit_id']]['summary']['repair_tier'],repair_policy='sabdab-v7-repair-v2',operational_group=row['group'],
                query_provenance=[s['provenance'] for s in sites],query_functional_atoms_rebuilt=[s['functional_atoms_rebuilt'] for s in sites],query_modelled_residue=[s['modelled_residue'] for s in sites])
            assert len(sites)==next(r['q'] for r in records if r['id']==cid)
        records.sort(key=lambda r:r['id'])
        def blobs():
            for r in records:
                start,size=positions[r['id']];spool.seek(start);yield spool.read(size)
        atomic_json(out/'ids.json',dict(ids=[[r['id'],r['split']] for r in records]))
        if not (out/'store-v2/verification.json').exists():pg._write_store(out,'sabdab',records,types,blobs(),{},4,fields=fields,data_kind='paired',zstd_level=1)
    policy=BucketPolicy((256,512,768,1024,1536),(4,2,2,1,1))
    manifest=pl.build_manifest(ROOT/'graphs','sabdab',policy,4,pool_path=ROOT/'pool-v7-repair-v2/sabdab.tsv',data_kind='paired',record_provenance=pins)
    manifest.update(release_active=False,exclude_rebuilt_site_labels=True,augmentation_role_policy=dict(schema_version=1,records={},unit_roles={r['unit_id']:r['operational_role'] for r in rows}))
    atomic_json(out/pl.MANIFEST,manifest)
    candidate=read(OLD/'candidate-manifests-v2/candidate.json');candidate.update(version='pool-v7-repair-v2',release_active=False,exclude_rebuilt_site_labels=True,pool_summary_sha256=digest(ROOT/'pool-v7-repair-v2/summary.json'))
    for entry in candidate['sources']:
        if entry['dataset']=='sabdab':entry.update(manifest=str(out/pl.MANIFEST),manifest_sha256=digest(out/pl.MANIFEST))
        else:
            dest=ROOT/'pool-v7-repair-v2'/(entry['dataset']+'-manifest.json');shutil.copyfile(entry['manifest'],dest);assert digest(dest)==entry['manifest_sha256'];entry['manifest']=str(dest)
    atomic_json(ROOT/'pool-v7-repair-v2/candidate.json',candidate)
    v1.write_rows(ROOT/'graph-reuse.parquet',receipt)
    for c in cached.values():c.close()


def audit(store,decisions,rows):
    native_rows=pq.read_table(OLD/'pools-v2/membership.parquet').to_pylist();old_kept={r['unit_id']:r for r in native_rows if r['source']=='sabdab'}
    included={r['unit_id'] for r in rows if r['source']=='sabdab'};swaps=[]
    for uid,r in old_kept.items():
        if uid in included:continue
        d=decisions.get(uid,{});rep=d.get('representative_id')
        assert d.get('membership_action')=='withhold_redundant_native_copy' and rep in included,(uid,d)
        assert r['operational_role']==store.by_id[rep]['summary']['operational_role']
        swaps.append(dict(unit_id=uid,representative_id=rep,operational_role=r['operational_role']))
    native_qual=read(H/'_runtime/sabdab-v7-pkai-build-v1/full/summary.json')['by_role'];v1f=read(V1/'repair-summary.json')['funnel'];holds={r['unit_id'] for r in read(AUDIT/'scope-holds.json')['records']}
    funnel=[]
    for stage in ['prepared','qualifying','after_duplicate_review','fraction_0p5']:
        if stage=='prepared':current=collections.Counter(r['summary']['operational_role'] for r in store.rows);native=dict(current)
        elif stage=='qualifying':
            current=collections.Counter(r['summary']['operational_role'] for r in store.rows if r['summary']['status']=='qualified' and r['id'] not in holds);native={k:v['qualified'] for k,v in native_qual.items()}
        else:
            def count(rr):return dict(collections.Counter(r['operational_role'] for r in rr if r['source']=='sabdab' and (stage!='fraction_0p5' or r['operational_role']=='validation' or r['min_fraction']<=.5+1e-12)))
            native=count(native_rows);current=count(rows)
        assert all(current.get(role,0)>=native.get(role,0) for role in ['train','validation']),(stage,native,current)
        funnel.append(dict(stage=stage,native=native,v1=next(r['repaired'] for r in v1f if r['stage']==stage),v2=dict(current)))
    sites=collections.defaultdict(collections.Counter);tier_counts=collections.Counter();qc=[];labelled_records=collections.defaultdict(collections.Counter)
    poolmap={r['unit_id']:r for r in rows if r['source']=='sabdab'}
    for row in store.rows:
        tier_counts[row['summary']['repair_tier']]+=1
        if row['id'] not in included:continue
        md=store.raw(row['id'])['metadata'];role=row['summary']['operational_role'];mask='train_mask' if role=='train' else 'eval_mask'
        for exclusion in [False,True]:
            key=(role,exclusion)
            eligible=[s for s in md['sites'] if s[mask] and not (exclusion and (s['functional_atoms_rebuilt'] or s['modelled_residue']))]
            if any(s['interface'] for s in eligible):
                labelled_records[key]['with_labelled_interface']+=1
                if role=='validation' or poolmap[row['id']]['min_fraction']<=.5+1e-12:labelled_records[key]['fraction_0p5_with_labelled_interface']+=1
            for s in md['sites']:
                if not s[mask]:continue
                rebuilt=s['functional_atoms_rebuilt'] or s['modelled_residue']
                if exclusion and rebuilt:continue
                sites[key]['usable_labelled_sites']+=1
                sites[key]['interface_labelled_sites']+=int(s['interface'])
        qc.append(dict(unit_id=row['id'],repair_tier=row['summary']['repair_tier'],observed_heavy_rmsd_A=row['summary'].get('qc',{}).get('observed_heavy_rmsd_A'),flanking_residue_rmsd_A=row['summary'].get('qc',{}).get('flanking_residue_rmsd_A'),qc_json=json.dumps(row['summary'].get('qc',{}),sort_keys=True)))
    site_table=[dict(operational_role=role,exclude_rebuilt_site_labels=option,**dict(c)) for (role,option),c in sites.items()]
    v1.write_rows(ROOT/'repair-qc.parquet',qc)
    atomic_json(ROOT/'native-preservation.json',dict(status='passed',native_kept=len(old_kept),native_kept_present=len(set(old_kept)&included),representative_swaps=swaps,missing_without_swap=[],funnel=funnel))
    atomic_json(ROOT/'repair-summary.json',dict(prepared=len(store.rows),tiers=dict(tier_counts),admitted=len(included),funnel=funnel,labelled_site_counts=site_table,labelled_interface_record_counts=[dict(operational_role=role,exclude_rebuilt_site_labels=option,**dict(c)) for (role,option),c in labelled_records.items()],
        sabdab_ab_ag_units_per_epoch_50pct=sum(r['source']=='sabdab' and r['operational_role']=='train' and r['min_fraction']<=.5+1e-12 for r in rows),
        pinder_ab_ag_units_per_epoch_50pct=216,release_active=False))


def run(args):
    require_compute(threads=17);v1.ROOT=ROOT;v1.AugmentationStore=TierStore;v1.review_pair=review_pair_v2
    store=assemble(args.shards);check_class_c(store)
    if (ROOT/'duplicate-membership.parquet').exists():decisions={r['unit_id']:r for r in pq.read_table(ROOT/'duplicate-membership.parquet').to_pylist()}
    else:decisions=v1.review(store)
    policy=read(ROOT/'duplicate-policy.json');policy['default_label_mask_equivalence_required']=True;atomic_json(ROOT/'duplicate-policy.json',policy)
    rows=pools(store,decisions);audit(store,decisions,rows)
    graph_build(store,rows);v1.write_provenance(store,rows)
    store.close()

# pools() is the frozen v1 implementation with only the output version/path changed.

def pools(store,decisions):
    from pkabench.training_pools import min_fractions,rank,SEED
    previous=pq.read_table(OLD/'pools-v2/membership.parquet').to_pylist();out=ROOT/'pool-v7-repair-v2';out.mkdir(exist_ok=True)
    authority=H/'jax-Ka-sabdab-repair/config/v7-split-authority-v2.json'
    assignments={r['unit_id']:r for r in pq.read_table(AUDIT/'rescope/proposed-assignments.parquet').to_pylist()}
    units={r['unit_id']:r for r in pq.read_table(H/'_runtime/sabdab-v7-roles-v2/audit/units.parquet').to_pylist()}
    component_group={}
    for r in previous:
        for c in r['matched_components']:
            if c in component_group and component_group[c]!=r['group']:raise ValueError('Frozen operational component group inconsistent')
            component_group[c]=r['group']
    rows=[r for r in previous if r['source']!='sabdab'];new=[]
    for uid,d in sorted(decisions.items()):
        if d['membership_action']!='include_native':continue
        r=store.by_id[uid]['summary'];old=units[uid];a=assignments[uid];role=r['operational_role']
        if a['operational_role']!=role:raise ValueError('Repair changed split authority')
        components=a['matched_components'];groups={component_group[c] for c in components if c in component_group}
        if len(groups)>1:raise ValueError('Recovered record would bridge frozen operational groups')
        group=next(iter(groups)) if groups else 'published:'+min(components)
        new.append(dict(unit_id=uid,id=uid.split(':',1)[1],source='sabdab',operational_role=role,group=group,
            stratum='published_abag_component',group_stratum='published_abag_component',n_res=r['n_res'],matched_components=components,
            native_source_split=old['native_split'],native_component=old['native_component'],source_groups=old['source_groups'],release_active=False))
    # Freeze group fractions as well as the explicitly immutable non-SAbDab rows.
    # New published groups enter between the original seeded-hash rank anchors.
    import bisect
    frozen={r['group']:r['min_fraction'] for r in previous if r['operational_role']=='train'}
    strata={r['group']:r['stratum'] for r in previous+new if r['operational_role']=='train'}
    ranked=dict(frozen)
    for stratum in sorted(set(strata.values())):
        anchors=sorted((rank(g,SEED,'pool-v7-native-v1'),frozen[g]) for g in frozen if strata[g]==stratum)
        hashes=[h for h,f in anchors];bins=collections.defaultdict(list)
        for g in sorted(strata):
            if strata[g]==stratum and g not in frozen:bins[bisect.bisect_left(hashes,rank(g,SEED,'pool-v7-native-v1'))].append(g)
        for position,gg in bins.items():
            gg.sort(key=lambda g:rank(g,SEED,'pool-v7-native-v1'))
            lo=anchors[position-1][1] if position else 0.;hi=anchors[position][1] if position<len(anchors) else 1.
            for i,g in enumerate(gg,1):ranked[g]=lo+(hi-lo)*i/(len(gg)+1)
    for r in new:r['min_fraction']=round(ranked[r['group']],9) if r['operational_role']=='train' else None
    rows+=new
    if {r['group'] for r in rows if r['operational_role']=='train'}&{r['group'] for r in rows if r['operational_role']=='validation'}:raise ValueError('Group split overlap')
    # Existing non-SAbDab membership/fractions and exact TSV bytes are immutable.
    for source in ['pinder','pkpdb']:
        assert [r for r in rows if r['source']==source]==[r for r in previous if r['source']==source]
        for suffix in ['', '-val']:shutil.copyfile(OLD/'pools-v2'/(source+suffix+'.tsv'),out/(source+suffix+'.tsv'))
    from sabdab_v7_training_pools import write_tsv
    for suffix,role in [('', 'train'),('-val','validation')]:write_tsv(out/('sabdab'+suffix+'.tsv'),[r for r in new if r['operational_role']==role])
    write_rows(out/'membership.parquet',rows)
    summary=dict(version='pool-v7-repair-v2',release_active=False,roles_unchanged=True,authority_sha256=digest(authority),
        pinder_pkpdb_rows_identical=True,counts={s:dict(collections.Counter(r['operational_role'] for r in rows if r['source']==s)) for s in ['pinder','pkpdb','sabdab']},
        fraction_0p5=dict(collections.Counter(r['source'] for r in rows if r['operational_role']=='train' and r['min_fraction']<=.5+1e-12)),
        rank_policy='original seeded hash, salt and existing group fractions frozen; novel SAbDab groups interpolated between original stratum rank anchors to preserve every PINDER/pKPDB entry')
    atomic_json(out/'summary.json',summary);return rows


if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__);p.add_argument('--shards',type=int,default=16);run(p.parse_args())
