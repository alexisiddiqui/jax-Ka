"""Whole-Fv side semantics; no pool/store builds or training runs.

The optional integration checks read two original PINDER records. Reference
functions come directly from main d2c7f82, not from a rewritten expected path.
"""
import gzip
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import types

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxpropka.parameters import ALPHABET
from jaxpropka.topology import load_topology
from pkanet.allres import state_graph
from pkatrain import production_residue as pr,production_graphs as pg,gqt_paired_pinder as gp

ROOT=Path(__file__).resolve().parents[1]
BASE='d2c7f82'


def reference(name):
    path='src/'+name.replace('.','/')+'.py'
    base=os.environ.get('FV_MAIN_SRC')
    raw=(Path(base)/path.removeprefix('src/')).read_text() if base else subprocess.check_output(['git','show',BASE+':'+path],cwd=ROOT,text=True)
    module=types.ModuleType(name.rsplit('.',1)[0]+'._fv_reference_'+name.rsplit('.',1)[1])
    module.__package__=name.rsplit('.',1)[0]
    exec(compile(raw,BASE+':'+path,'exec'),module.__dict__)
    return module


def exact(a,b):
    assert jax.tree.structure(a)==jax.tree.structure(b)
    for x,y in zip(jax.tree.leaves(a),jax.tree.leaves(b)):
        x,y=np.asarray(x),np.asarray(y)
        assert x.dtype==y.dtype and x.shape==y.shape and x.tobytes()==y.tobytes()


def toy_atoms():
    import biotite.structure as struc
    centers=np.array([[0,0,0],[0,30,0],[4,0,0],[4,30,0],[0,0,5],[4,30,5]],float)
    names=['N','CA','C','O','CB','CG','OD1','OD2','OXT']
    offset=np.array([[-1,.5,0],[0,0,0],[1,.3,0],[1,1.3,0],[0,-1,0],[0,-2,0],[-1,-3,0],[1,-3,0],[2,.3,0]])
    a=struc.AtomArray(len(centers)*len(names));a.chain_id=np.repeat(['H','H','L','L','G','G'],len(names))
    a.res_id=np.repeat([1,2,1,2,1,2],len(names));a.res_name[:]='ASP';a.atom_name=np.tile(names,len(centers))
    a.element=np.tile(['N','C','C','O','C','C','O','O','O'],len(centers));a.coord=(centers[:,None]+offset).reshape(-1,3)
    return a


def toy_folder(root,cid='toy',sides=True):
    from biotite.structure.io import pdbx
    folder=root/pg.PINDER/'entries'/cid;folder.mkdir(parents=True)
    atoms=toy_atoms();file=pdbx.CIFFile();pdbx.set_structure(file,atoms)
    with gzip.open(folder/'AB.cif.gz','wt') as f:file.write(f)
    sites=[];labels={s:[] for s in ['AB','A','B']}
    for i,(c,n) in enumerate(zip(atoms.chain_id[::9],atoms.res_id[::9])):
        partner='A' if c in ['H','L'] else 'B'
        sites.append(dict(chain=str(c),resnum=int(n),icode='',group='ASP',partner=partner,
            train_mask=True,eval_mask=True,interface=True,w_burial=.5,w_interface=1.,partner_distance_A=4.,rsa_free=.5))
        row=[str(c),int(n),'','ASP',4.+i/10];labels['AB'].append(row);labels[partner].append(row)
    (folder/'sites.json').write_text(json.dumps(sites));(folder/'labels.json').write_text(json.dumps({'pkai':labels}))
    (folder/'meta.json').write_text(json.dumps({'partner_is_side':{'H':'A','L':'A','G':'B'}} if sides else {}))
    return folder,atoms


def side_row():
    a=toy_atoms();topology=load_topology(a,gap_policy='cap',freeze_disulfides=True)
    sides=np.array([0 if k.chain in ['H','L'] else 1 for k in topology.keys],np.int16)
    rsa,chain,i,j,d=pr.residue_geometry(a,topology.keys,sides)
    # Intentionally retain H-L contacts from a chain-based input list to
    # ensure every public sampler/target refuses them independently.
    _,_,ci,cj,cd=pr.residue_geometry(a,topology.keys)
    return dict(rsa=rsa,chain=chain,side=sides,i=ci.astype(np.int64),j=cj.astype(np.int64),d=cd),topology


def nodes_for(topology, chain=None):
    from pkanet.allres import backbone_table
    nodes=np.zeros((topology.n_residues,24),np.float32);nodes[:,ALPHABET.index('D')]=1
    nodes[:,20]=topology.nterm;nodes[:,21]=topology.cterm
    return np.concatenate((nodes,backbone_table(topology.backbone,topology.chain_index if chain is None else chain)),axis=1)


def test_three_chain_graph_masks_preserve_physical_features(tmp_path):
    from pkatrain.production_position import pair_mask
    folder,atoms=toy_folder(tmp_path);topology=load_topology(atoms,gap_policy='cap',freeze_disulfides=True)
    graph,info=pg._pinder_one(tmp_path,'toy','train');sides=np.asarray(info['residue_side'])
    physical=topology.chain_index;nb=graph['neighbors'];hl=(sides[:,None]==sides[nb])&(physical[:,None]!=physical[nb])
    assert hl.any() and graph['branch_edge_mask'][1][hl].all()
    assert (graph['edge'][...,19][hl]==0).all()
    assert not np.any(graph['branch_edge_mask'][1]&(sides[:,None]!=sides[nb]))
    sr,sn=graph['site_residue'],graph['site_neighbors'];site_same=sides[sr,None]==sides[sr[sn]]
    exact(graph['branch_site_edge_mask'][1],graph['site_edge_mask']&site_same)
    free=state_graph(graph,'free',sides);exact(free['edge_mask'],graph['branch_edge_mask'][1])
    dense=pair_mask({**free,'position_chain':jnp.asarray(physical)})
    assert np.asarray(dense)[0,2] and not np.asarray(dense)[0,4]
    legacy=reference('pkanet.allres')
    exact(state_graph(graph,'free'),legacy.state_graph(graph,'free'))
    assert state_graph(graph,'bound',sides) is graph


def test_both_graph_builders_and_loader_keep_side_metadata(tmp_path,monkeypatch):
    folder,_=toy_folder(tmp_path);expected,info=pg._pinder_one(tmp_path,'toy','train')
    monkeypatch.setattr(gp,'_ROOT',tmp_path)
    receipt=gp._prepare_one(dict(id='toy',split='train',cluster_id='unit',ctype='Ab/Ag',source_hashes={}))
    with np.load(gp.experiment_root(tmp_path)/'graphs/toy/graph.npz') as data:
        for name in pg.FIELDS['pinder']:exact(data[name],expected[name])
    raw=expected;row={**receipt,'residue_side':info['residue_side']}
    capacity=(row['n'],row['k'],row['q'],row['s'],row['sk'])
    loaded=gp._load_one(raw,row,capacity,dict(burial=1.,interface=1.))[0]
    exact(loaded['residue_side'],np.stack([np.asarray(info['residue_side'],np.int32)]*2))
    assert loaded['nodes'].shape[-1]==24


def test_side_metadata_requires_complete_consistent_partition(tmp_path):
    folder,atoms=toy_folder(tmp_path);topology=load_topology(atoms,gap_policy='cap',freeze_disulfides=True)
    sites=json.loads((folder/'sites.json').read_text());sites[0]['partner']='B'
    (folder/'sites.json').write_text(json.dumps(sites))
    with pytest.raises(ValueError,match='conflicting'):gp.residue_sides(topology,folder)
    (folder/'meta.json').write_text('{}');sites=[s for s in sites if s['chain']!='G'];sites[0]['partner']='A'
    (folder/'sites.json').write_text(json.dumps(sites))
    with pytest.raises(ValueError,match='every chain'):gp.residue_sides(topology,folder)


def test_free_rsa_and_contacts_use_joint_fv():
    row,topology=side_row();legacy=pr.residue_geometry(toy_atoms(),topology.keys)
    fresh=pr.residue_geometry(toy_atoms(),topology.keys,row['side'])
    exact(fresh[0][:,0],legacy[0][:,0]);exact(fresh[1],legacy[1])
    assert np.any(fresh[0][:4,1]<legacy[0][:4,1])
    assert np.all(row['side'][fresh[2]]!=row['side'][fresh[3]])
    assert np.all(fresh[0][:,1]+1e-6>=fresh[0][:,0])


def test_global_query_attention_isolated_by_side():
    from pkatrain.production_global_query import allowed
    row,topology=side_row();nodes=nodes_for(topology)
    g=dict(global_backbone=jnp.asarray(nodes[:,-14:]),node_mask=jnp.ones(6),allow_cross_chain=False,
        residue_side=jnp.asarray(row['side']))
    mask=np.asarray(allowed(g,jnp.array([0,2,4])))
    assert mask[0,2] and mask[1,0] and not mask[0,4] and not mask[2,0]
    old=reference('pkatrain.production_global_query');g.pop('residue_side')
    exact(allowed(g,jnp.array([0,2,4])),old.allowed(g,jnp.array([0,2,4])))


def test_hl_disulfide_remains_bonded_in_free_fv_gate():
    from pkanet.allres import backbone_table
    from pkanet.graph import SIDECHAIN_ATOMS,sidechain_features
    from pkatrain import production_gate as gate,production_loading as pl
    row,topology=side_row();bb=backbone_table(topology.backbone,topology.chain_index)
    points=[{} for _ in range(6)];points[0]={'SG':np.array([2.,0,0])};points[2]={'SG':np.array([4.,0,0])}
    sc=sidechain_features(topology.backbone,points)
    table=object.__new__(gate.DisulfideTable);table.backbone=lambda _:bb;table.sidechains=lambda _:sc;table.slot=SIDECHAIN_ATOMS.index('SG')
    bonded,legacy=table.flags('toy');assert bonded[[0,2]].all() and not legacy.any()
    bonded,free=table.flags('toy',sides=row['side']);assert free[[0,2]].all()
    old=reference('pkatrain.production_gate');exact(table.flags('toy'),old.DisulfideTable.flags(table,'toy'))
    src=object.__new__(pl.PinderSource);src.disulfides=table;src.drop_bonded_cys=False
    nodes=nodes_for(topology);nodes[:,:20]=0;nodes[:,ALPHABET.index('C')]=1
    graph=dict(nodes=np.stack([nodes,nodes]),node_mask=np.ones((2,6)),residue_side=np.stack([row['side']]*2))
    graph,_=src._cys(graph,dict(nodes=nodes),'toy',6,np.ones(2,bool),True)
    assert graph['disulfide'][1,[0,2]].all()
    labels,_=gate.targets({k:jnp.asarray(v[1]) for k,v in graph.items()},10.)
    assert not np.asarray(labels)[[0,2]].any()


def test_every_pair_sampler_and_target_excludes_hl():
    row,topology=side_row();side=row['side'];a,b=pr.surface_pairs(row)
    assert np.all(side[a]!=side[b])
    same=(side[row['i']]==side[row['j']]);assert same.any()
    assert not pr.pair_targets(row,row['i'][same],row['j'][same]).any()
    for seed in range(10):
        a,b,t,w=pr.sample_pairs(row,np.random.default_rng(seed),64);assert w.any() and np.all(side[a]!=side[b])
        a,c,t,m,v=pr.within_sample(row,np.random.default_rng(seed),anchors=6,candidates=6)
        assert v.any() and np.all(side[np.broadcast_to(a[:,None],c.shape)[m>0]]!=side[c[m>0]])
    # Same-side-only neighbours never qualify a residue as interface.
    hl={**row,'i':row['i'][same],'j':row['j'][same],'d':row['d'][same]}
    assert not pr.interface_mask(hl).any()


def test_quartets_may_span_h_and_l_but_every_pair_crosses_sides():
    row,topology=side_row();nodes=nodes_for(topology)
    nodes[:,20:22]=0  # All ASP side-chain classes; no terminus-charge cancellation.
    support=pr.quartet_support(row,np.ones(6,bool),pr.quartet_classes(nodes))
    general,chemical=pr.quartet_pool(support,np.random.default_rng(21),limit=128)
    assert len(general)>0 and len(chemical)>0
    for q in [general,chemical]:
        i,j,k,l=q.T
        assert np.all(row['side'][i]!=row['side'][j]) and np.all(row['side'][k]!=row['side'][l])
        assert np.any(row['chain'][i]!=row['chain'][k])
        assert not np.any(support['native'][i,l]|support['native'][k,j])
    # A cache entry created for the old physical partition must not leak.
    pr.QUARTET_POOLS.pop('toy-cache',None)
    old={k:v for k,v in row.items() if k!='side'}
    old_pools=pr.quartet_pools(old,'toy-cache',nodes,np.ones(6,bool))
    pools=pr.quartet_pools(row,'toy-cache',nodes,np.ones(6,bool))
    assert any(not np.array_equal(p,o) for p,o in zip(pools,old_pools))


def test_retyping_and_hotspot_mask_choose_whole_sides():
    row,_=side_row();side=row['side']
    # Repeated nodes supply enough eligible contacts for the existing minimum.
    n=18;r=dict(rsa=np.full((n,2),.5,np.float32),chain=np.repeat([0,1,2],6),side=np.repeat([0,0,1],6))
    i,j=np.meshgrid(np.arange(12),np.arange(12,18),indexing='ij');r.update(i=i.ravel(),j=j.ravel(),d=np.full(i.size,4.,np.float32))
    for seed in range(20):
        idx,types,mask,valid=pr.retype(r,np.full(n,ALPHABET.index('D')),np.random.default_rng(seed))
        assert valid and len(np.unique(r['side'][idx[mask>0]]))==1
    kept,stats=pr.hotspot_keep(row,None,'random',.5,0.,np.random.default_rng(0))
    for c in [0,1]:assert kept[side==c].sum()==max(1,int(np.floor(.5*np.sum(side==c)+.5)))
    kept,_=pr.hotspot_keep2(row,None,'random',.5,0.,np.random.default_rng(0),0)
    assert kept[side==1].all() and not kept[side==0].all()


def test_chain_quartet_masks_pool_both_fv_chains_and_metadata_guards(tmp_path):
    row,topology=side_row();nodes=jnp.asarray(nodes_for(topology))[None]
    a,b=pr.chain_sides(nodes,jnp.ones((1,6)),jnp.ones((1,6)),jnp.array([0]),sides=jnp.asarray(row['side'])[None])
    exact(a,np.array([[1,1,1,1,0,0]],bool));exact(b,np.array([[0,0,0,0,1,1]],bool))
    path=tmp_path/'pool.tsv'
    path.write_text('id\tstratum\tgroup\tside_a\tuniprots\n'+
        'fv1\tAb/Ag\tg1\t0\t["H1","Lshared","Ag1"]\n'+
        'fv2\tAb/Ag\tg2\t0\t["H2","Lshared","Ag2"]\n'+
        'fv3\tAb/Ag\tg3\t0\t["H3","L3","Ag3"]\n')
    meta=pr.chain_metadata(path);assert pr.chain_guard(meta['fv1'],meta['fv2'])=='uniprot'
    role,q=pr.chain_quartet_batch(['fv1','fv2','fv3'],3,meta,8,np.random.default_rng(0))
    assert role.tolist()==[0,0,0] and q[:,3].sum()==2
    assert not any(set(r[:2])=={0,1} for r in q if r[3])
    p=pr.initialize_edges({'head':{'w':jnp.zeros((4,1))}},1);z=jax.random.normal(jax.random.PRNGKey(2),(3,6,4))
    sa=jnp.tile(a,(3,1));sb=jnp.tile(b,(3,1));values=pr.chain_quartet_terms(p,z,sa,sb,jnp.asarray(q),jnp.ones(3))
    assert np.isfinite(np.asarray(values[:4])).all() and float(values[2])==2


def test_residue_table_requires_side_rsa_certificate(tmp_path):
    folder=pg.output(tmp_path,'pinder')/'table';folder.mkdir(parents=True)
    row,_=side_row();arrays=dict(rsa=row['rsa'],chain=row['chain'],side=row['side'],offsets=np.array([0,6]),
        pair_offsets=np.array([0,len(row['i'])]),pair_i=row['i'],pair_j=row['j'],pair_d=row['d'])
    for name,array in arrays.items():np.save(folder/(name+'.npy'),array)
    (folder/'ids.json').write_text('["toy"]');(folder/'verification.json').write_text('{}')
    with pytest.raises(ValueError,match='certify'):pr.ResidueTable(tmp_path,'table')
    (folder/'verification.json').write_text(json.dumps(dict(free_unit='side',files={'side.npy':hashlib.sha256((folder/'side.npy').read_bytes()).hexdigest()})))
    read=pr.ResidueTable(tmp_path,'table').row('toy')
    assert np.all(read['side'][read['i']]!=read['side'][read['j']])


def test_auxiliary_contact_score_excludes_same_side_chains(tmp_path,monkeypatch):
    from pkatrain import production_aux as aux
    folder,atoms=toy_folder(tmp_path);graph,info=pg._pinder_one(tmp_path,'toy','train')
    monkeypatch.setattr(aux,'ProductionStore',lambda _:types.SimpleNamespace(raw=lambda _:graph,close=lambda:None))
    _,scores,_=aux._scores_one((tmp_path,'toy',tmp_path/'unused'))
    topology=load_topology(atoms,gap_policy='cap',freeze_disulfides=True);side=np.asarray(info['residue_side']);expected=[]
    residues=[topology.residue(i) for i in range(topology.n_residues)]
    for query in graph['query_residue']:
        distances=[np.linalg.norm(residues[query].coord[:,None]-r.coord[None,:],axis=-1).min()
            for i,r in enumerate(residues) if side[i]!=side[query]]
        expected.append(aux.contact_score(distances))
    np.testing.assert_allclose(scores,expected,atol=1e-6,rtol=1e-6)


def test_alt_free_graph_keeps_hl_and_refuses_chain_rsa(tmp_path):
    from pkatrain import production_alt as alt
    from pkanet.allres import backbone_table
    _,atoms=toy_folder(tmp_path);raw,info=pg._pinder_one(tmp_path,'toy','train')
    topology=load_topology(atoms,gap_policy='cap',freeze_disulfides=True)
    n=len(topology.keys);s=len(raw['site_residue']);capacity=(n,raw['neighbors'].shape[1],len(raw['query_residue']),s,raw['site_neighbors'].shape[1])
    graph=gp._load_one(raw,dict(n=n,q=6,residue_side=info['residue_side']),capacity,dict(burial=1.,interface=1.))[0]
    bb=backbone_table(topology.backbone,topology.chain_index);graph['nodes']=np.concatenate((graph['nodes'],np.stack([bb,bb])),axis=-1)
    graph['rsa_residue']=np.full((2,n),.5,np.float32)
    record={**raw,'backbone':bb,'rsa_free_apo':np.full(n,.5,np.float32)}
    unchanged,reason=alt.free_branch(graph,record,n,capacity)
    assert unchanged is graph and reason=='side_rsa_unavailable'
    actual,reason=alt.free_branch(graph,{**record,'rsa_side_aware':True},n,capacity)
    assert reason is None
    sides=np.asarray(info['residue_side']);nb=actual['neighbors'][1]
    exact(actual['edge_mask'][1],raw['edge_mask']&(sides[:,None]==sides[nb]))
    assert actual['edge_mask'][1,0][nb[0]==2].all()
    sr,sn=actual['site_residue'][1],actual['site_neighbors'][1]
    assert not np.any(actual['site_edge_mask'][1]&(sides[sr,None]!=sides[sr[sn]]))
    # The default two-chain/chain-isolated path is byte-identical to main.
    legacy_graph={k:v for k,v in graph.items() if k!='residue_side'}
    old=reference('pkatrain.production_alt')
    exact(alt.free_branch(legacy_graph,record,n,capacity),old.free_branch(legacy_graph,record,n,capacity))


def test_mixed_pool_metadata_supplies_sides_for_every_record(tmp_path,monkeypatch):
    from pkatrain import production_loading as pl
    output=pg.output(tmp_path,'pinder');store=output/'store-v2';store.mkdir(parents=True)
    (store/'verification.json').write_text('{}');pool=tmp_path/'pool.tsv';pool.write_text('unit fixture')
    dims=dict(n=6,k=6,q=6,s=6,sk=6)
    rows=[dict(id='fv',split='train',residue_side=[0,0,0,0,1,1],**dims),
        dict(id='native',split='train',chain_codes=[0,0,0,1,1,1],**dims)]
    (store/'records.json').write_text(json.dumps(rows))
    monkeypatch.setattr(pl,'ProductionStore',lambda _:types.SimpleNamespace(ids=['fv','native'],
        raw=lambda _:dict(w_burial=np.ones(6),w_interface=np.ones(6)),close=lambda:None))
    monkeypatch.setattr(pl,'_pool',lambda *_:({cid:dict(min_fraction='1') for cid in ['fv','native']},pool))
    manifest=pl.build_manifest(tmp_path,'pinder',workers=1)
    assert [r['residue_side'] for r in manifest['records']]==[r.get('residue_side',r.get('chain_codes')) for r in rows]
    # Mixing an old record with no provenance must fail rather than invent a
    # side code or produce inconsistent graph keys in the same batch.
    rows[1].pop('chain_codes');(store/'records.json').write_text(json.dumps(rows))
    with pytest.raises(ValueError,match='every record'):pl.build_manifest(tmp_path,'pinder',workers=1)


@pytest.mark.parametrize('kind',['non-Ab/Ag','nanobody'])
def test_real_legacy_graphs_geometry_samplers_and_losses_match_main(kind,monkeypatch):
    runtime=Path(os.environ.get('FV_LEGACY_RUNTIME','/home/coulson/oc/lina4225/_runtime/jax-Ka/pkabench'))
    audit=runtime/'pretraining/pinder-pkai-fv-v1/build/audit.json'
    if not audit.exists():pytest.skip('read-only integration dataset unavailable')
    cases=[r for r in json.loads(audit.read_text())['unchanged'] if r['kind']==kind and r['split']=='train']
    case=min(cases,key=lambda r:int(r['membership_row'].split('\t')[5]));cid=case['id']
    print('main parity:',kind,cid,flush=True)
    baseline_pg=reference('pkatrain.production_graphs');baseline=reference('pkatrain.production_residue')
    graph,_=pg._pinder_one(runtime,cid,'train');old,_=baseline_pg._pinder_one(runtime,cid,'train');exact(graph,old)
    folder=pg.source(runtime,f'{pg.PINDER}/entries/{cid}');atoms=gp._read_cif_gz(folder/'AB.cif.gz')
    topology=load_topology(atoms,gap_policy='cap',freeze_disulfides=True)
    assert gp.residue_sides(topology,folder) is None
    store=types.SimpleNamespace(raw=lambda _:dict(nodes=np.zeros((len(topology.keys),24))))
    baseline.W['store']=store;monkeypatch.setitem(pr.W,'store',store);monkeypatch.setenv('PKABENCH_RUNTIME',str(runtime))
    result=pr._one(cid);old_result=baseline._one(cid);exact(result[:6],old_result);assert result[6] is None
    _,rsa,chain,i,j,d,*_=result;r=dict(rsa=rsa,chain=chain,i=i.astype(np.int64),j=j.astype(np.int64),d=d)
    for name in ['surface_pairs','interface_mask','drsa']:
        exact(getattr(pr,name)(r),getattr(baseline,name)(r))
    for name in ['sample_pairs','within_sample']:
        exact(getattr(pr,name)(r,np.random.default_rng(7)),getattr(baseline,name)(r,np.random.default_rng(7)))
    aa=topology.native_index
    exact(pr.retype(r,aa,np.random.default_rng(8)),baseline.retype(r,aa,np.random.default_rng(8)))
    exact(pr.hotspot_keep(r,None,'random',.5,.1,np.random.default_rng(9)),baseline.hotspot_keep(r,None,'random',.5,.1,np.random.default_rng(9)))
    g=pr.quartet_support(r,np.ones(len(chain),bool),np.zeros(len(chain),np.int8))
    old_g=baseline.quartet_support(r,np.ones(len(chain),bool),np.zeros(len(chain),np.int8));exact(g,old_g)
    exact(pr.quartet_pool(g,np.random.default_rng(4)),baseline.quartet_pool(old_g,np.random.default_rng(4)))
    # Contact-head values AND gradients on the real record, including within
    # and burial targets. The full encoder objective has a separate probe.
    a,b,t,w=pr.sample_pairs(r,np.random.default_rng(5),32);params=pr.initialize_edges({'head':{'w':jnp.zeros((4,1))}},3)
    z=jax.random.normal(jax.random.PRNGKey(1),(len(chain),4));target=jnp.asarray(t)
    def loss(module,z):
        import optax
        logits=module.pair_logits(params,z,jnp.asarray(a),jnp.asarray(b))
        return jnp.mean(optax.sigmoid_binary_cross_entropy(logits,target))
    exact(jax.value_and_grad(lambda x:loss(pr,x))(z),jax.value_and_grad(lambda x:loss(baseline,x))(z))


def test_full_objective_main_and_weight_zero_identity():
    base=os.environ.get('FV_MAIN_SRC')
    if not base:pytest.skip('set FV_MAIN_SRC to the read-only d2c7f82 src snapshot')
    probe=ROOT/'tests/fv_side_probe.py'
    def run(src):
        env={**os.environ,'PYTHONPATH':str(src),'PYTHONDONTWRITEBYTECODE':'1','JAX_PLATFORMS':'cpu','GQT_PARAMETER_SCALING':'1','GQT_ATTENTION':'jax'}
        result=subprocess.run([sys.executable,str(probe),str(src)],capture_output=True,text=True,env=env,timeout=600)
        assert result.returncode==0,result.stderr[-6000:]
        return json.loads(result.stdout.strip().splitlines()[-1])
    old=run(base);new=run(ROOT/'src');assert old['base']==new['base']
    assert new['base']==new['zero_with_side_and_quartet_fields']
    assert old['quartets_on']==new['quartets_on']
    assert new['quartets_on']==new['quartets_on_with_physical_sides']
