"""V7 operational gates and explicitly non-independent legacy diagnostics.

Default is the full validation. --pipeline-ids bounds an end-to-end pipeline
check only; it never constitutes a model result. Native Fv views preserve H+L.
"""
import argparse,hashlib,json,types,zlib,os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import cpu_attention
import jax
import jax.numpy as jnp
from pkabench.runtime import require_compute,atomic_json,digest
from pkatrain import production_v7 as v7,production_residue as pr
from pkatrain.production_loading import _pad
from pkanet import allres
from pkanet.model import PKPDB_PK_MOD
import legacy_gates as gates


def layout(row):
 r=dict(row);r['chain']=pr.interaction_sides(row)
 surf=r['rsa'][:,1]>=pr.SURFACE_RSA
 rec=np.flatnonzero(surf & (r['chain']==0));par=np.flatnonzero(surf & (r['chain']==1))
 a,b=np.repeat(rec,len(par)),np.tile(par,len(rec));target=pr.pair_targets(r,a,b)
 n=len(r['rsa']);label=np.isin(np.minimum(a,b)*n+np.maximum(a,b),r['i']*n+r['j'])
 return dict(r=r,rec=rec,par=par,contact=(a[target>.5],b[target>.5]),all=(a,b,label))


def setup(pool,source,ids):
 gates.sd=types.SimpleNamespace(VAL=ids,LAYOUT={cid:layout(source.residues.row(cid)) for cid in ids},
  logits=gates.logits,sigmoid=gates.sigmoid,mean_cross=gates.mean_cross,win=gates.win,binary_metrics=gates.binary_metrics)
 gates.STRATUM={cid:pr.CHAIN_CLASS_NAMES[pool.meta[cid][0]] if pool.meta[cid][0] in (0,1,2) else 'unclassed' for cid in ids}
 gates.STRATUM={c:('Ab/Ag' if s=='abag' else s) for c,s in gates.STRATUM.items()}
 gates.ROLE={cid:pool.meta[cid][1] if pool.meta[cid][0]==2 else None for cid in ids}
 gates.UNIPROT={}
 for cid in ids:
  s,c=cid.split(':',1)
  if s=='pinder' and '__fv__' not in c:gates.UNIPROT[cid]=pr.chain_uniprot(c)
  else:
   raw=source.store.raw(cid);side=gates.sd.LAYOUT[cid]['r']['chain']
   gates.UNIPROT[cid]=[hashlib.sha256(raw['nodes'][side==k,:20].tobytes()).hexdigest() for k in (0,1)]
 gates.SAME={}
 rng=np.random.default_rng(gates.SEED)
 for i,c in enumerate(ids):
  candidates=[j for j,k in enumerate(ids) if j!=i and gates.STRATUM[c]==gates.STRATUM[k] and pr.chain_guard(pool.meta[c],pool.meta[k]) is None]
  gates.SAME[i]=[int(x) for x in rng.choice(candidates,min(5,len(candidates)),replace=False)]


def embed_cohort(pool,source,params,emb,ids):
 fn=jax.jit(lambda p,g:allres.outputs(p,emb,g))
 Z={};ZM={};pka=[];pka_clean=[];paired=[];interface=[];paired_clean=[];interface_clean=[];fv={};mask_fallback=0
 for cid in ids:
  graphs,targets,mask,_,_,_,valid=source.load([cid]);n=source.by_id[cid]['n']
  # All-residue inference consumes the residue graph and query mapping only.
  free={k:np.asarray(graphs[k][0,1]) for k in (*allres.FIELDS,'residue_side') if k in graphs}
  result=fn(params,free);Z[cid]=np.asarray(result['edge_embedding'])[:n]
  predicted=np.asarray(result['query_pka']);active=np.asarray(mask[0]);q=len(source.store.raw(cid)['query_residue'])
  pka.extend(np.abs(predicted[:q]-targets[0,1,:q]).tolist())
  bound={k:np.asarray(graphs[k][0,0]) for k in (*allres.FIELDS,'residue_side') if k in graphs}
  bresult=fn(params,bound);pka.extend(np.abs(np.asarray(bresult['query_pka'])[:q]-targets[0,0,:q]).tolist())
  raw=source.store.raw(cid);bonded,_=source.disulfides.flags(cid,sides=source.residues.row(cid).get('side'))
  from pkatrain.production_gate import bonded_queries
  clean=~bonded_queries(raw,bonded)
  pka_clean.extend(np.abs(predicted[:q][clean]-targets[0,1,:q][clean]).tolist())
  pka_clean.extend(np.abs(np.asarray(bresult['query_pka'])[:q][clean]-targets[0,0,:q][clean]).tolist())
  bpred=np.asarray(bresult['query_pka'])[:q]
  error=np.abs((bpred-predicted[:q])-(targets[0,0,:q]-targets[0,1,:q]))
  iface=np.asarray(raw['interface'],bool)
  paired.extend(error.tolist());interface.extend(error[iface].tolist())
  paired_clean.extend(error[clean].tolist());interface_clean.extend(error[clean&iface].tolist())
  row=source.residues.row(cid)
  oracle=source.oracles.record(cid)
  kept,stats=pr.hotspot_keep(row,oracle,'pesto',.5,0.,np.random.default_rng((20261030,0,zlib.crc32(cid.encode()))))
  mask_fallback+=int(stats[2]);fullkeep=np.r_[kept,np.zeros(len(free['nodes'])-n,bool)]
  masked={**free,'nodes':pr.mask_nodes_np(free['nodes'],fullkeep)}
  ZM[cid]=np.asarray(fn(params,masked)['edge_embedding'])[:n]
  if pool.meta[cid][0]==2:
   physical=row['chain'];ab=pool.meta[cid][1]
   chains=np.unique(physical[pr.interaction_sides(row)==ab])
   if len(chains)>1:
    # Compare an isolated antibody physical chain to whole-Fv context; Ag stays isolated.
    single_side=np.where(pr.interaction_sides(row)==ab,physical,physical.max()+1)
    single_side=np.pad(single_side,(0,len(free['nodes'])-n))
    single={**free,'edge_mask':free['edge_mask'] & (single_side[:,None]==single_side[free['neighbors']])}
    single['residue_side']=single_side
    zs=np.asarray(fn(params,single)['edge_embedding'])[:n]
    fv[cid]=(Z[cid],zs,physical,chains)
  print('embedded',cid,flush=True)
 mean=lambda x:float(np.mean(x)) if len(x) else None
 ps=dict(state_mae=mean(pka),state_observations=len(pka),clean_state_mae=mean(pka_clean),clean_observations=len(pka_clean),
  paired_mae=mean(paired),interface_paired_mae=mean(interface),clean_paired_mae=mean(paired_clean),clean_interface_paired_mae=mean(interface_clean))
 ps.update(state=ps['state_mae'],interface=ps['interface_paired_mae'],state_no_bonded=ps['clean_state_mae'],interface_no_bonded=ps['clean_interface_paired_mae'])
 ps['selection']=ps['state_mae']+ps['interface_paired_mae'] if ps['interface_paired_mae'] is not None else None
 ps['selection_no_bonded']=ps['clean_state_mae']+ps['clean_interface_paired_mae'] if ps['clean_interface_paired_mae'] is not None else None
 return Z,ZM,fv,ps,mask_fallback

def fv_gates(pool,e,Z,fv,view):
 """Legacy Fv contact/blind bidirectional gates and <4+3ln2-A edge AUROC.

 Five deterministic guarded decoys per case keep the operational cohort bounded;
 all positive Fv cases are scored. Antigen embeddings retain whole-side context.
 """
 data={};full=gates.sd.LAYOUT
 for cid,(zf,zs,physical,chains) in fv.items():
  L=full[cid];ab=pool.meta[cid][1];ag=1-ab;own=chains[0]
  rows=np.flatnonzero((L['r']['chain']==ab)&((physical==own) if view.endswith('own') else True))
  agrows=np.flatnonzero(L['r']['chain']==ag)
  # The Fv check uses all heavy-atom contacts, without the standard
  # swap gate's free-RSA surface filter.
  r=L['r'];contact=pr.soft(r['d'])>.5;ca,cb=r['i'][contact],r['j'][contact]
  orient=r['chain'][ca]==ab;ia=np.where(orient,ca,cb);ib=np.where(orient,cb,ca)
  keep=np.isin(ia,rows);ia,ib=ia[keep],ib[keep]
  data[cid]=dict(z=zs if view.startswith('single') else zf,zag=zf,rows=rows,agrows=agrows,ia=ia,ib=ib,r=L['r'])
 per={k:[] for k in ('vary_antigen','vary_antibody','blind_vary_antigen','blind_vary_antibody','edge_auroc')};cases={}
 for cid,v in data.items():
  if not len(v['ia']) or not len(v['rows']) or not len(v['agrows']):continue
  rng=np.random.default_rng([20261120,len(cid),sum(map(ord,cid))])
  true=float(gates.sigmoid(gates.logits(e,v['z'][v['ia']],v['zag'][v['ib']])).mean())
  blind=gates.mean_cross(e,v['z'][v['rows']],v['zag'][v['agrows']])[0]
  a,b=np.repeat(v['rows'],len(v['agrows'])),np.tile(v['agrows'],len(v['rows']))
  labels=pr.pair_targets(v['r'],a,b)>.5
  probs=gates.sigmoid(gates.logits(e,v['z'][a],v['zag'][b]))
  edge=gates.binary_metrics(labels,probs)['auroc']
  others=[oid for oid in data if oid!=cid and pr.chain_guard(pool.meta[cid],pool.meta[oid]) is None
          and gates.UNIPROT[oid][1-pool.meta[oid][1]]!=gates.UNIPROT[cid][1-pool.meta[cid][1]]]
  others=[str(x) for x in rng.choice(others,min(5,len(others)),replace=False)]
  wins={k:[] for k in per if k!='edge_auroc'}
  for oid in others:
   o=data[oid];epi=np.unique(o['ib']);par=np.unique(o['ia'])
   if len(epi):
    dec=float(gates.sigmoid(gates.logits(e,v['z'][v['ia']],o['zag'][rng.choice(epi,len(v['ia']))])).mean())
    wins['vary_antigen'].append(gates.win(true,dec))
    wins['blind_vary_antigen'].append(gates.win(blind,gates.mean_cross(e,v['z'][v['rows']],o['zag'][o['agrows']])[0]))
   if len(par):
    dec=float(gates.sigmoid(gates.logits(e,o['z'][rng.choice(par,len(v['ib']))],v['zag'][v['ib']])).mean())
    wins['vary_antibody'].append(gates.win(true,dec))
    wins['blind_vary_antibody'].append(gates.win(blind,gates.mean_cross(e,o['z'][o['rows']],v['zag'][v['agrows']])[0]))
  case={k:float(np.mean(w)) if w else None for k,w in wins.items()};case['edge_auroc']=edge
  for k,value in case.items():
   if value is not None:per[k].append(value)
  cases[cid]=case
 result={k:dict(mean=float(np.mean(v)) if v else None,n=len(v),se=float(np.std(v)/np.sqrt(len(v))) if v else None) for k,v in per.items()}
 return dict(complexes=len(cases),own_chain_policy='first antibody physical chain in store order',decoys_per_case=5,
  edge_contact_threshold_A=float(4+3*np.log(2)),gates=result,per_case=cases)


def evaluate(pool,source,params,emb,ids,cache=None,signature=None):
 setup(pool,source,ids)
 cachefile=Path(str(cache)+'.npz') if cache else None;metafile=Path(str(cache)+'.json') if cache else None
 if cachefile and cachefile.exists() and metafile.exists() and v7.read(metafile)['signature']==signature:
  meta=v7.read(metafile);assert meta['ids']==ids and digest(cachefile)==meta['npz_sha256']
  with np.load(cachefile,allow_pickle=False) as saved:
   Z={cid:saved['z'+str(i)] for i,cid in enumerate(ids)};ZM={cid:saved['m'+str(i)] for i,cid in enumerate(ids)};fv={}
   for i,cid in enumerate(ids):
    if cid not in meta['fv']:continue
    row=source.residues.row(cid);ab=pool.meta[cid][1]
    fv[cid]=(Z[cid],saved['s'+str(i)],row['chain'],np.unique(row['chain'][pr.interaction_sides(row)==ab]))
  ps=meta['pka'];fallback=meta['mask_fallback'];print('embedding cache loaded',len(ids),flush=True)
 else:
  Z,ZM,fv,ps,fallback=embed_cohort(pool,source,params,emb,ids)
  if cachefile:
   cachefile.parent.mkdir(parents=True,exist_ok=True);arrays={}
   for i,cid in enumerate(ids):
    arrays['z'+str(i)]=Z[cid];arrays['m'+str(i)]=ZM[cid]
    if cid in fv:arrays['s'+str(i)]=fv[cid][1]
   tmp=cachefile.with_suffix('.partial.npz');np.savez(tmp,**arrays);os.replace(tmp,cachefile)
   atomic_json(metafile,dict(signature=signature,ids=ids,fv=list(fv),pka=ps,mask_fallback=fallback,npz_sha256=digest(cachefile)))
 e=jax.tree.map(np.asarray,params)['aux_redge'];out={'pka':ps,'mask_pesto_fallback_complexes':fallback,'fv_views':{}}
 def mode_gates(mode):
  print('gates start',mode,len(ids),flush=True)
  zp=Z if mode=='unmasked' else ZM
  ze=Z if mode=='unmasked' else {cid:gates.compose(Z[cid],ZM[cid],gates.sd.LAYOUT[cid]['r']['chain'],1) for cid in ids}
  within,edges=gates.within_edges(e,ze);print('within/edges done',mode,flush=True)
  result={**gates.comparisons(e,Z,zp),'within_complex':within,'edges_10A_free':edges}
  print('comparisons done',mode,flush=True);return result
 # Each task reads immutable context and uses its own deterministic RNG. The
 # copied numerical gate definitions are unchanged; CPU tasks share no mutations.
 with ThreadPoolExecutor(5) as ex:
  modes={m:ex.submit(mode_gates,m) for m in ('unmasked','varying')}
  views={v:ex.submit(fv_gates,pool,e,Z,fv,v) for v in ('single/own','fv/own','fv/full')}
  for mode,future in modes.items():out[mode]=future.result()
  for view,future in views.items():out['fv_views'][view]=future.result()
 return out


def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--pool-config',required=True);ap.add_argument('--model',required=True);ap.add_argument('--output',required=True);ap.add_argument('--pipeline-ids');ap.add_argument('--pipeline-check',action='store_true');ap.add_argument('--cache-dir');args=ap.parse_args()
 require_compute(threads=4,allow_comp1400=True)
 pool=v7.Pool(args.pool_config)
 modelpath=Path(args.model)
 if (modelpath/'model.json').exists():
  params,info=allres.load(modelpath);emb=allres.embedding_function(info)
 else:
  from pkatrain.trainer import load_checkpoint
  protocol=v7.read(modelpath/'protocol.json');selection=v7.read(modelpath/'selection.json')
  params,engine,_,emb=v7.model(protocol['seed'],protocol['arm'])
  checkpoint=modelpath/'checkpoints'/f"epoch-{selection['selected_epoch']:03d}"
  params,_,_=load_checkpoint(checkpoint,(params,engine.optimizer.init(params)))
  info=dict(params_sha256=digest(checkpoint/'state.npz'))
 source=v7.MixedPaired(pool,False,batch=1)
 # Retain oracle identities even though evaluation loading is unmasked.
 bounded=v7.read(args.pipeline_ids) if args.pipeline_ids else None
 diagnostics=v7.read(pool.resolve(pool.config['legacy_diagnostics']))
 cohorts={s:[s+':'+r['id'] for r in pool.records(s,'val')] for s in pool.paired}
 cohorts.update({'legacy_'+role:['pinder:'+c for c in ids] for role,ids in diagnostics.items()})
 report=dict(pipeline_check_only=bool(args.pipeline_check or bounded),model=str(args.model),checkpoint_sha256=info['params_sha256'],pool=pool.config['name'],columns={})
 try:
  for name,ids in cohorts.items():
   expected=len(ids)
   if bounded:
    key='diagnostic_'+name[7:] if name.startswith('legacy_') else name
    ids=[c for c in ids if c.split(':',1)[1] in bounded[key]]
   status='operational validation' if not name.startswith('legacy_') else ('diagnostic: v7-validation subset' if name=='legacy_validation' else 'diagnostic: NON-INDEPENDENT; no selection or veto')
   report['columns'][name]=dict(status=status,expected_records=expected,scored_records=len(ids),gates=evaluate(pool,source,params,emb,ids,cache=Path(args.cache_dir)/name if args.cache_dir else None,signature=info['params_sha256']+digest(pool.path)+'embedding-pka-v2'))
   atomic_json(args.output,report)
  # pKPDB is site-only: its pKa column is scored, paired gates are inapplicable.
  pk=v7.pk_source(pool,False);records=pool.records('pkpdb','val');expected=len(records)
  if bounded:records=[r for r in records if r['id'] in bounded['pkpdb']]
  predict=jax.jit(jax.vmap(lambda p,g:allres.outputs(p,emb,g)['query_shift'],in_axes=(None,0)))
  try:rows=v7.pt._pkpdb_rows(predict,params,pk,records,v7.LoaderConfig(workers=2))
  finally:pk.close()
  report['columns']['pkpdb']=dict(status='operational validation; site-only',expected_records=expected,scored_records=len(records),pka=v7.pt.pkpdb_metrics(rows))
  report['completed']=True;atomic_json(args.output,report)
 finally:source.close()

if __name__=='__main__':main()
