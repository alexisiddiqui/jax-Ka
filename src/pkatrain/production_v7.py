"""Explicit pool-config joint training; legacy production_train remains unchanged.

Each paired epoch visits PINDER and SAbDab once, in common size buckets. The
pKPDB stream continues across epochs, exactly as in production_train.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path

import numpy as np

from pkabench.runtime import atomic_json, digest, require_compute
from . import production_loading as pl, production_residue as pr
from . import production_train as pt
from .augmentation_store import AugmentationStore
from .loading import BucketPolicy, LoaderConfig, PRODUCTION_BOUNDS

VARIANT = 'relations-4-1-allres-cut15'
ARMS = {'control': (0., 0.), 'nodrsa': (0., 0.), 'q03': (.3, 0.), 'qc': (.3, .15), 'conly': (0., .15)}


def read(path):
    return json.loads(Path(path).read_text())


class Pool:
    """One swappable config, source-qualified IDs and explicit path relocation."""
    def __init__(self, path):
        self.path = Path(path).resolve(); self.config = read(path)
        if self.config['schema'] != 1: raise ValueError('unknown pool config')
        if self.config['fraction'] != .5: raise ValueError('this recipe requires pool fraction 0.5')
        self.base = self.path.parent
        for key in ('chain_metadata','legacy_diagnostics','uniprot_mapping'):
            if self.config.get(key+'_sha256') and digest(self.resolve(self.config[key]))!=self.config[key+'_sha256']:
                raise ValueError('pool sidecar changed: '+key)
        self.manifests = {}
        for source, entry in self.config['sources'].items():
            filename = self.resolve(entry['manifest'])
            if digest(filename) != entry['manifest_sha256']: raise ValueError('manifest changed: '+source)
            m = read(filename)
            for row in m['records']:
                if row['source'] != source: raise ValueError('source provenance mismatch')
            m['store'] = self.resolve(m['store'])
            for patch in m.get('record_overrides', []): patch['store'] = self.resolve(patch['store'])
            self.manifests[source] = m
        self.paired = [s for s, m in self.manifests.items() if pl.manifest_kind(m) == 'paired']
        self.rows = {s+':'+r['id']: {**r, 'id': s+':'+r['id']} for s in self.paired for r in self.manifests[s]['records']}
        allrows = [r for m in self.manifests.values() for r in m['records']]
        groups = lambda split: {r['operational_group'] for r in allrows if r['split'] == split}
        if groups('train') & groups('val'): raise ValueError('v7 operational group leakage')
        self.policy = BucketPolicy(PRODUCTION_BOUNDS, (16,)*len(PRODUCTION_BOUNDS))
        self.capacities = self.policy.capacities(list(self.rows.values()))
        self.eval_policy = BucketPolicy((256,512,768,1024,1536), (16,)*5)
        self.eval_capacities = self.eval_policy.capacities(list(self.rows.values()))
        self.meta = {k: (v['class'], v['side_a'], frozenset(v['groups']), tuple(v['guard_ids']))
                     for k,v in read(self.resolve(self.config['chain_metadata'])).items()}

    def resolve(self, value):
        value = os.path.expandvars(value)
        if '$' in value: raise ValueError('unresolved path environment: '+value)
        path = Path(value)
        return str(path if path.is_absolute() else self.base/path)

    def records(self, source, split, fraction=.5):
        return pl.select(self.manifests[source],split,fraction)

    def plans(self, seed, epoch, chain=True):
        records = [r for r in self.rows.values() if r['split']=='train' and r['min_fraction']<=.5+1e-12]
        pair = self.policy.plans(records,np.random.default_rng((seed,epoch,1)))
        info = None
        if chain:
            before = Counter(c for batch in pair for c in batch)
            pair,info = pr.chain_regroup(pair,self.meta,{r['id']:self.policy.bucket(r['n']) for r in records},8)
            if before != Counter(c for batch in pair for c in batch): raise AssertionError('regroup changed visitation')
        pk = self.manifests['pkpdb']; policy = self.policy
        start = (epoch-1)*len(pair); stream = []; cycle = 0
        while len(stream)<start+len(pair):
            stream.extend(policy.plans(pl.select(pk,'train',.5),np.random.default_rng((seed,cycle,2)))); cycle+=1
        return pair,stream[start:start+len(pair)],info


    def check_hotspots(self):
        """Audit every required native train oracle through the actual masking path."""
        result = {}
        for source, entry in self.config['sources'].items():
            if not entry.get('require_hotspot'): continue
            oracle = required_hotspot(self, source)
            table = PackedAux(self.resolve(entry['packed_aux']),
                              {r['id']:r for r in self.manifests[source]['records']})
            records = self.records(source, 'train')
            failures = []
            for row in records:
                cid = row['id']
                record = oracle.record(cid)
                _, stats = pr.hotspot_keep(table.row(cid), record, 'pesto', .5, 0.,
                                          np.random.default_rng(17))
                if stats[2]: failures.append(cid)
            if failures:
                raise ValueError(f'{source} native PeSTo random fallback: {failures}')
            result[source] = dict(train_records=len(records), random_fallback_uses=0,
                                  exceptions=[], verification_sha256=oracle.verification_sha256)
        return result


class RequiredHotspot:
    """Fail closed before the recipe can silently use its legacy random fallback."""
    def __init__(self, table, sizes, source):
        self.table = table; self.sizes = sizes; self.source = source
        self.verification_sha256 = table.verification_sha256
        if table.metadata.get('smoke_only'):
            raise ValueError(source + ' native PeSTo store is a smoke-only stand-in')

    def record(self, cid):
        record = self.table.record(cid)
        if record is None:
            raise ValueError(f'{self.source} native PeSTo missing record {cid}; random fallback forbidden')
        score = np.asarray(record['pesto'])
        if score.shape != (self.sizes[cid],) or not np.isfinite(score).all():
            raise ValueError(f'{self.source} native PeSTo invalid/unscored record {cid}; random fallback forbidden')
        return record


def required_hotspot(pool, source):
    entry = pool.config['sources'][source]
    if not entry.get('hotspot'):
        raise ValueError(source + ' requires a native PeSTo hotspot path; random fallback forbidden')
    path = Path(pool.resolve(entry['hotspot']))
    files = ('metadata.json', 'verification.json', 'index.npz', 'records.bin')
    missing = [name for name in files if not (path/name).is_file()]
    if missing:
        raise FileNotFoundError(f'{source} native PeSTo hotspot store missing/incomplete: {path}; '
                                f'missing {missing}; run the Isambard PeSTo handoff before training')
    table = pr.HotspotStore(path)
    return RequiredHotspot(table, {r['id']:r['n'] for r in pool.manifests[source]['records']}, source)


class PackedAux:
    def __init__(self,path,records):
        self.store=AugmentationStore(path); self.verification_sha256=digest(Path(path)/'manifest.json')
        self.records=records
    def arrays(self,cid):
        frame=self.store.raw(cid);expected=self.records[cid]
        for key in ('native_coordinate_sha256','teacher_frame_sha256'):
            if key in expected and frame['metadata'].get(key)!=expected[key]:
                raise ValueError('auxiliary/native teacher pairing changed: '+cid+' '+key)
        return frame['arrays']
    def __call__(self,cid): return self.arrays(cid)['backbone']
    def row(self,cid):
        a=self.arrays(cid)
        return pr.cross_contacts({k:a[k] for k in ('rsa','chain','side','i','j','d')})
    def flags(self,cid,sides=None):
        a=self.arrays(cid); unit=a['chain'] if sides is None else sides
        pairs=a['ss_pairs']; n=len(unit); bonded=np.zeros(n,bool); own=bonded.copy()
        for i,j in pairs:
            bonded[[i,j]]=True
            if unit[i]==unit[j]: own[[i,j]]=True
        return bonded,own
    def contacts(self,cid): return self.arrays(cid)['query_bound']


class Routed:
    def __init__(self,tables):
        self.tables=tables; self.verification_sha256={s:t.verification_sha256 for s,t in tables.items()}
    def _get(self,cid):
        s,c=cid.split(':',1);return self.tables[s],c
    def __call__(self,cid):
        t,c=self._get(cid);return t(c)
    def row(self,cid):
        t,c=self._get(cid);return t.row(c)
    def flags(self,cid,sides=None):
        t,c=self._get(cid);return t.flags(c,sides=sides)
    def record(self,cid):
        t,c=self._get(cid);return t.record(c)


class NullOracle:
    verification_sha256='recipe-defined-random-fallback:no-native-pesto-record'
    def record(self,cid): return None


class Fallback:
    def __init__(self,base,extra):
        self.base=base;self.extra=extra
        self.verification_sha256=[base.verification_sha256,extra.verification_sha256]
    def _table(self,cid):
        index=getattr(self.base,'index',getattr(self.base,'by_id',None))
        if index is None: index=self.base.backbone.index
        return self.base if cid in index else self.extra
    def __call__(self,cid): return self._table(cid)(cid)
    def row(self,cid): return self._table(cid).row(cid)
    def flags(self,cid,sides=None): return self._table(cid).flags(cid,sides=sides)
    def record(self,cid):
        value=self.base.record(cid)
        return self.extra.record(cid) if value is None else value


class AlignedResidues:
    """Relabel an identical biological partition; never change RSA or contacts."""
    def __init__(self,table,records):
        self.table=table;self.records=records
        self.verification_sha256=table.verification_sha256
    def row(self,cid):
        row=self.table.row(cid);wanted=self.records[cid].get('residue_side')
        if wanted is None:return row
        before=np.asarray(pr.interaction_sides(row));after=np.asarray(wanted,np.int64)
        if before.shape!=after.shape:raise ValueError('native auxiliary side dimensions changed: '+cid)
        mapping=[]
        for code in np.unique(before):
            labels=np.unique(after[before==code])
            if len(labels)!=1:raise ValueError('native auxiliary partition changed: '+cid)
            mapping.append(int(labels[0]))
        if len(set(mapping))!=len(mapping):raise ValueError('native auxiliary sides merged: '+cid)
        return {**row,'side':after}


class _Raw:
    def __init__(self, sources, rows): self.sources=sources;self.rows=rows;self.checked=set()
    def raw(self,cid):
        s,c=cid.split(':',1);raw=self.sources[s].store.raw(c)
        if cid not in self.checked and 'residue_side' in self.rows[cid]:
            side=np.asarray(self.rows[cid]['residue_side'])
            expected=raw['edge_mask'] & (side[:,None]==side[raw['neighbors']])
            ss=side[raw['site_residue']]
            expected_site=raw['site_edge_mask'] & (ss[:,None]==ss[raw['site_neighbors']])
            if not np.array_equal(expected,raw['branch_edge_mask'][1]) or not np.array_equal(expected_site,raw['branch_site_edge_mask'][1]):
                raise ValueError('native biological partition differs from stored free geometry: '+cid)
            self.checked.add(cid)
        return raw


class BoundedStore:
    """Fail closed on an explicitly marked local sparse frame cache."""
    def __init__(self,store):
        self.store=store; marker=store.path/'bounded-frames.json'
        self.allowed=set(read(marker)['ids']) if marker.exists() else None
    def __getattr__(self,name): return getattr(self.store,name)
    def raw(self,cid):
        if self.allowed is not None and cid not in self.allowed and cid not in getattr(self.store,'routes',{}):
            raise FileNotFoundError('frame not fetched in bounded CPU cache: '+cid)
        return self.store.raw(cid)


class MixedPaired(pl.AuxPinderSource):
    """A real mixed batch, padded once; auxiliary tables dispatch by source."""
    def __init__(self,pool,training=True,quartets=0,batch=16,within='drsa'):
        self.sources={s:pl.source_from_manifest(pool.manifests[s],config=LoaderConfig(workers=1),fraction=.5)
                      for s in pool.paired}
        for source in self.sources.values(): source.store=BoundedStore(source.store)
        self.store=_Raw(self.sources,pool.rows); self.by_id=pool.rows
        policy=pool.policy if training else pool.eval_policy
        self.manifest={'dataset':'v7-paired','capacities':pool.capacities if training else pool.eval_capacities}
        self.policy=BucketPolicy(policy.bounds,(batch,)*len(policy.bounds))
        self.norms=pl.normalization({'records':list(pool.rows.values())},.5)
        self.pool=ThreadPoolExecutor(max_workers=int(os.environ.get('PKATRAIN_LOADER_WORKERS','4')))
        self.spread=True; self.sample_edges=training; self._visits={}; self.decoy_retype=False
        self.within_sample=within if training else False; self.strata=None; self.alt=None; self.quartet_count=quartets
        self.drop_bonded_cys=training
        backbone={};residues={};disulfides={};contact={};oracles={}
        from .production_inputs import BackboneTable
        from .production_gate import DisulfideTable
        for s in pool.paired:
            entry=pool.config['sources'][s]
            if 'packed_aux' in entry:
                path=pool.resolve(entry['packed_aux'])
                if entry.get('packed_aux_manifest_sha256') and digest(Path(path)/'manifest.json')!=entry['packed_aux_manifest_sha256']:
                    raise ValueError('packed native auxiliary manifest changed: '+s)
                table=PackedAux(path,{r['id']:r for r in pool.manifests[s]['records']})
                backbone[s]=residues[s]=disulfides[s]=table
            else:
                root=pool.resolve(entry['aux_root'])
                backbone[s]=BackboneTable(root,'pinder');residues[s]=pr.ResidueTable(root)
                disulfides[s]=DisulfideTable(root,'pinder')
                if entry.get('extra_aux_root'):
                    extra=pool.resolve(entry['extra_aux_root'])
                    backbone[s]=Fallback(backbone[s],BackboneTable(extra,'pinder'))
                    residues[s]=Fallback(residues[s],pr.ResidueTable(extra))
                    disulfides[s]=Fallback(disulfides[s],DisulfideTable(extra,'pinder'))
                residues[s]=AlignedResidues(residues[s],{r['id']:r for r in pool.manifests[s]['records']})
            oracles[s]=(required_hotspot(pool,s) if entry.get('require_hotspot') else
                        pr.HotspotStore(pool.resolve(entry['hotspot'])) if entry.get('hotspot') else NullOracle())
            if entry.get('extra_hotspot'):
                oracles[s]=Fallback(oracles[s],pr.HotspotStore(pool.resolve(entry['extra_hotspot'])))
        self.sidechains=Routed(backbone);self.residues=Routed(residues);self.disulfides=Routed(disulfides)
        # The burial-only head never consumes contact/interface targets. Keep its
        # unused slot explicitly zero; residue Siamese targets come from residues.
        self.contacts=lambda cid: np.zeros(self.by_id[cid]['q'],np.float32)
        self.oracles=Routed(oracles)
        self.hotspot=(self.oracles,'pesto',.5,0.,'one',.5) if training else None

    def _repair_label_mask(self,row,mask):
        if not any(source.exclude_rebuilt_site_labels for source in self.sources.values()):
            return mask
        # IDs route tensor reads; provenance must agree before choosing a source's
        # supervision policy. Use its original manifest row for the repair flags.
        source_id, separator, native_id = row['id'].partition(':')
        source = self.sources.get(source_id)
        native = source.by_id.get(native_id) if source is not None else None
        if (not separator or native is None or row.get('source') != source_id or
                source.manifest['dataset'] != source_id or native.get('source') != source_id or
                not native.get('source_native_id') or
                row.get('source_native_id') != native['source_native_id'] or row['q'] != native['q']):
            raise ValueError('repair label source provenance is missing or inconsistent: '+row['id'])
        return source._repair_label_mask(native,mask)

    def close(self):
        self.pool.shutdown(wait=True)
        for s in self.sources.values(): s.close()


# nodrsa (2026-11-29): control weights with unweighted distance within targets (baseline
# for the dRSA within-target weighting on the v7 pool).
DISTANCE_WITHIN={'nodrsa'}
def within_target(arm): return 'distance' if arm in DISTANCE_WITHIN else 'drsa'


def model(seed,arm):
    import jax
    from . import production_gate as pg
    p,_,predict=pt.make_model(seed,width=64,orientation=True,table=True,dihedrals=True,variant=VARIANT)
    p=pt.initialize_aux(p,seed,'ce','burial');p=pg.initialize(p,seed);p=pr.initialize_edges(p,seed)
    emb=pt.model_inputs(1,True,'all',0.,True,True,False,VARIANT)[0]
    qw,cw=ARMS[arm]
    engine=pt.AuxEngine(p,1.,.1,'ce','bound','burial',emb,gate_weight=.1,gate_cys_weight=10.,
        residue_burial=True,residue_edge_weight=.1,residue_burial_siamese=True,within_weight=.3,
        hotspot_mask='pesto',quartet_weight=qw,chain_quartet_weight=cw,chain_quartet_tau=1.,chain_quartet_k=32)
    return p,engine,predict,emb


def pk_source(pool,training):
    from .production_inputs import BackboneTable
    from .production_gate import DisulfideTable
    entry=pool.config['sources']['pkpdb'];root=pool.resolve(entry['aux_root'])
    # Keep the v6c training buckets for both streams. Evaluation uses the native
    # catalogue envelope; neither policy changes valid graph nodes or labels.
    policy=pool.policy if training else pool.eval_policy
    manifest={**pool.manifests['pkpdb'],'bucket_policy':policy.to_json(),
              'capacities':policy.capacities(pool.manifests['pkpdb']['records'])}
    source=pl.PkpdbSource(manifest,config=LoaderConfig(workers=2),
        sidechains=BackboneTable(root,'pkpdb'),aux=training)
    source.disulfides=DisulfideTable(root,'pkpdb');source.drop_bonded_cys=training
    source.store=BoundedStore(source.store)
    return source


def update(pool,source,pk,params,state,engine,pair_ids,pk_ids,seed,epoch,number,rate):
    import jax
    import jax.numpy as jnp
    graphs,targets,mask,wb,wi,_,valid=source.load(pair_ids)
    stats=pr.chain_stats()
    if engine.chain_quartet_weight:
        role,q=pr.chain_quartet_batch(pair_ids,len(valid),pool.meta,16,np.random.default_rng((pr.CHAIN_SALT,seed,epoch,number)),stats)
        graphs={**graphs,'chain_role':role,'chain_quartet':q}
    k1,k2=jax.random.split(jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(seed+200003),epoch),number))
    (loss,aux),g1=engine.paired_value_grad(params,*jax.device_put((graphs,targets,mask,wb,wi,valid)),k1)
    pk_loss,g2=engine.pkpdb_value_grad(params,*jax.device_put(pk.load(pk_ids)),k2)
    new,state,finite=engine.apply(params,state,g1,g2,jnp.asarray(rate,jnp.float32))
    terms=np.asarray(aux[4],float)
    if not bool(finite) or not np.isfinite([float(loss),float(pk_loss),*terms]).all(): raise FloatingPointError('nonfinite v7 smoke/update')
    return new,state,dict(paired=float(loss),pkpdb=float(pk_loss),total=float(loss+pk_loss),terms=terms.tolist(),chain=stats)


def validation(pool,params,engine,predict):
    from .gqt_paired_pinder import _metrics
    source=MixedPaired(pool,False);pk=pk_source(pool,False);config=LoaderConfig(workers=2)
    try:
        groups={}
        for s in pool.paired:
            records=[pool.rows[s+':'+r['id']] for r in pool.records(s,'val')]
            groups[s]=_metrics(pt._pinder_rows(engine,params,source,records,config))
        records=[r for r in pool.rows.values() if r['split']=='val']
        combined=_metrics(pt._pinder_rows(engine,params,source,records,config))
        pkrows=pt._pkpdb_rows(predict,params,pk,pool.records('pkpdb','val'),config)
        return dict(selection=combined['state_mae']+combined['interface_paired_mae'],paired=groups,
                    combined=combined,pkpdb=pt.pkpdb_metrics(pkrows))
    finally: source.close();pk.close()


def train(args):
    import jax
    from .trainer import save_checkpoint,load_checkpoint
    from .gqt_crop_radius import EPOCHS,PATIENCE,MIN_DELTA,learning_rate
    require_compute(threads=16)
    if jax.default_backend()!='gpu': raise RuntimeError('Full training is authorized on Isambard GPU only')
    pool=Pool(args.pool_config);pool.check_hotspots()
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    p,e,predict,_=model(args.seed,args.arm);state=e.optimizer.init(p)
    protocol=dict(pool_config_sha256=digest(args.pool_config),pool=pool.config,arm=args.arm,seed=args.seed,
        recipe='50-asym50-w064',parameters=pt.parameter_count(p),epochs=EPOCHS,patience=PATIENCE,
        training_bucket_policy=pool.policy.to_json(),
        **({'within_target':'distance'} if args.arm in DISTANCE_WITHIN else {}),
        validation='regular v7 operational only; legacy783 diagnostic-only',code_sha256=digest(__file__))
    if (out/'protocol.json').exists() and read(out/'protocol.json')!=protocol: raise ValueError('resume protocol changed')
    atomic_json(out/'protocol.json',protocol)
    history=[json.loads(l) for l in (out/'history.jsonl').read_text().splitlines()] if (out/'history.jsonl').exists() else []
    if history: p,state,_=load_checkpoint(out/'checkpoints'/f"epoch-{history[-1]['epoch']:03d}",(p,state))
    best=min(history,key=lambda h:h['validation']['selection']) if history else None
    stale=history[-1]['stale'] if history else 0
    source=MixedPaired(pool,True,128 if ARMS[args.arm][0] else 0,within=within_target(args.arm));pk=pk_source(pool,True)
    try:
        for epoch in range(len(history)+1,EPOCHS+1):
            if stale>=PATIENCE:break
            pair,pkplans,regroup=pool.plans(args.seed,epoch,bool(ARMS[args.arm][1]));values=[]
            for number,(ids,pids) in enumerate(zip(pair,pkplans),1):
                p,state,v=update(pool,source,pk,p,state,e,ids,pids,args.seed,epoch,number,
                    pt.lr_scale(16)*learning_rate(epoch,number,len(pair)));values.append(v)
            val=validation(pool,p,e,predict)
            improved=best is None or val['selection']<best['validation']['selection']-MIN_DELTA
            stale=0 if improved else stale+1
            row=dict(epoch=epoch,updates=len(pair),stale=stale,validation=val,regroup=regroup,
                train_loss={k:float(np.mean([v[k] for v in values])) for k in ('paired','pkpdb','total')},
                auxiliary_terms=np.mean([v['terms'] for v in values],axis=0).tolist(),
                chain_quartets_drawn=np.sum([v['chain']['drawn'] for v in values],axis=0).tolist())
            save_checkpoint(out/'checkpoints'/f'epoch-{epoch:03d}',p,state,dict(epoch=epoch))
            with (out/'history.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            if best is None or val['selection']<best['validation']['selection']:best=row
            print(json.dumps(row),flush=True)
        atomic_json(out/'selection.json',dict(selected_epoch=best['epoch'],validation=best['validation']))
    finally:source.close();pk.close()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--pool-config',required=True)
    p.add_argument('--arm',choices=ARMS,required=True);p.add_argument('--seed',type=int,choices=(17,29,43),required=True)
    p.add_argument('--output',required=True);train(p.parse_args())


if __name__=='__main__':main()
