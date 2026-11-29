"""Frozen-token, surface-descriptor and target-subspace diagnostics, offline.

The historical scorer scripts execute at import (score_masked2 also raises on
import). Load their pure helper definitions by AST; keep their metric definitions,
thresholds and draw rules, replacing physical chains with interaction sides.
"""
import argparse,ast,csv,json,os,re,zlib
from collections import defaultdict
from pathlib import Path
import numpy as np
import jax
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr
from pkabench.runtime import atomic_json,require_compute,digest
from pkatrain import production_residue as pr
from pkanet.allres import load

REPO=Path(__file__).resolve().parents[5]
ROOT=Path('/home/coulson/oc/lina4225/_runtime/abdata-v6c')
MODELS=Path('/home/coulson/oc/lina4225/fv-units-inbox/edge-spectral')
SEED=20261029

def read(p):return json.loads(Path(p).read_text())
def serialisable(value):
    if isinstance(value,dict):return {k:serialisable(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [serialisable(v) for v in value]
    if isinstance(value,np.integer):return int(value)
    if isinstance(value,(float,np.floating)):return float(value) if np.isfinite(value) else None
    return value
def definitions(path,names):
    ns=dict(np=np,re=re,CHUNK=65536);tree=ast.parse(path.read_text())
    exec(compile(ast.Module(body=[x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name in names],type_ignores=[]),str(path),'exec'),ns)
    return ns

SCORER=REPO/'experiments/4_backbone/scripts/quartet-rank/v1'
D=definitions(SCORER/'score_decoy.py',{'gelu','logits','sigmoid','binary_metrics','win'})
M=definitions(SCORER/'score_masked2.py',{'anchor_metrics','chain_name','chain_uniprot','same_stratum_partners'})
_PAIR=jax.jit(pr.pair_logits_from)

def fast_logits(e,za,zb):
    """Production float32 head, validated against the old NumPy scorer.

    Adaptive power-of-two padding bounds recompiles without turning short
    contact lists into 65,536-pair calls. All calculations remain on CPUs.
    """
    values=[]
    for start in range(0,len(za),65536):
        a,b=za[start:start+65536],zb[start:start+65536];n=len(a);cap=1<<max(5,(n-1).bit_length())
        if n<cap:a=np.pad(a,[(0,cap-n),(0,0)]);b=np.pad(b,[(0,cap-n),(0,0)])
        values.append(np.asarray(_PAIR({'aux_redge':e},a,b))[:n])
    return np.concatenate(values) if values else np.zeros(0,np.float32)

def token_data(out):
    tokens={};metadata={}
    for task in range(16):
        file=out/'tokens'/f'part-{task:03d}';info=read(file.with_suffix('.json'))
        with np.load(file.with_suffix('.npz')) as arrays:
            for r in info['records']:
                cid=r['id'];assert cid not in tokens
                tokens[cid]={name:arrays[f"{r['key']}/{name}"].copy() for name in ['aa','p6c-control']+(['p5-control'] if r['split']=='val' else [])};metadata[cid]=r
    assert sum(r['split']=='val' for r in metadata.values())==783
    return tokens,metadata

def rows():
    with (ROOT/'pool/pinder-val.tsv').open() as f:return list(csv.DictReader(f,delimiter='\t'))

def layouts(table,val):
    result={}
    for row in val:
        cid=row['id'];r=table.row(cid)
        # Preserve canonical side 0/1, including both H and L on the Fv side.
        side=pr.interaction_sides(r);surface=np.nan_to_num(r['rsa'][:,1],nan=0.)>=pr.SURFACE_RSA
        a=np.flatnonzero(surface&(side==0));b=np.flatnonzero(surface&(side==1))
        soft=pr.pair_targets(r,np.repeat(a,len(b)),np.tile(b,len(a))).reshape(len(a),len(b))
        iface=pr.interface_mask(r)
        uni=M['chain_uniprot'](cid) if not row.get('unit')=='Fv' else ['UNDEFINED','UNDEFINED']
        role=uni.index('UNDEFINED') if row['stratum']=='Ab/Ag' and uni.count('UNDEFINED')==1 else None
        if row.get('unit')=='Fv':
            role=0;meta=read(Path('/home/coulson/oc/lina4225/_runtime/jax-Ka/pkabench/pretraining/pinder-pkai-fv-v1/entries')/cid/'structure.json')
            source=meta['chosen_source_record'];ag={x['original'][0] for x in meta['alias_residue_maps'][source]['parts']['Ag']}
            for part in source.split('--'):
                label,u=part.split('__')[1].rsplit('_',1)
                if M['chain_name'](label) in ag:uni[1]=u
        result[cid]=dict(r=r,a=a,b=b,soft=soft,y=soft>0,iface=iface,uni=uni,role=role,stratum=row['stratum'],Fv=row.get('unit')=='Fv')
    return result

def pair_matrix(e,z,a,b):
    return fast_logits(e,np.repeat(z[a],len(b),axis=0),np.tile(z[b],(len(a),1))).reshape(len(a),len(b))

def spectral(matrices):
    result={}
    for treatment in ['raw','centred']:
        mats={name:np.asarray(m,np.float64)-(np.mean(m) if treatment=='centred' else 0.) for name,m in matrices.items()}
        svd={name:np.linalg.svd(m,full_matrices=False) for name,m in mats.items() if m.size}
        rank={};capture={}
        for name,(u,s,vh) in svd.items():
            if s.sum()<=1e-12:rank[name]=None;continue
            p=s/s.sum();rank[name]=float(np.exp(-np.sum(p[p>0]*np.log(p[p>0]))))
        for name,m in mats.items():
            energy=np.square(m).sum()
            for target,(u,s,vh) in svd.items():
                for k in [1,2,4,8]:
                    kk=min(k,len(s));active=s[:kk]>max(s[0]*1e-6,1e-12);projection=(u[:,:kk].T@m@vh[:kk].T)*np.outer(active,active)
                    capture[f'{name}|{target}|{k}']=None if energy<1e-12 or s[0]<1e-12 else float(np.square(projection).sum()/energy)
        result[treatment]=dict(effective_rank=rank,capture=capture)
    result['training']=training_capture(matrices)
    return result

def training_capture(matrices):
    """Exact stage-2 convention: centred free prediction, uncentred target."""
    s=np.asarray(matrices['free'],np.float64);s=s-s.mean() if s.size else s
    energy=np.square(s).sum();capture={}
    for target,t in matrices.items():
        t=np.asarray(t,np.float64)
        if not t.size:continue
        u,sigma,vh=np.linalg.svd(t,full_matrices=False)
        for k in [1,2,4,8]:
            kk=min(k,len(sigma));active=sigma[:kk]>max(sigma[0]*1e-6,1e-8)
            p=(u[:,:kk].T@s@vh[:kk].T)*np.outer(active,active)
            capture[f'free|{target}|{k}']=None if np.var(t)<=1e-12 or not active.any() else float(np.square(p).sum()/max(energy,1e-8*s.size))
    return dict(effective_rank={},capture=capture)

def base(out):
    out=Path(out);tokens,metadata=token_data(out);val=rows();layout=layouts(pr.ResidueTable(ROOT/'runtime'),val)
    heads={name:jax_to_numpy(load(MODELS/name)[0]['aux_redge']) for name in ['p6c-control','p5-control']}
    arrays={};records=[];spectra=[]
    for index,row in enumerate(val):
        cid=row['id'];l=layout[cid];a,b=l['a'],l['b'];z=tokens[cid]
        for name in heads:
            arrays[f'{index}/{name}']=pair_matrix(heads[name],z[name][1],a,b)
        arrays[f'{index}/y']=l['y'];arrays[f'{index}/a']=a;arrays[f'{index}/b']=b
        ga,gb,mask,target=pr.topk_grid(l['r'],np.ones(len(l['r']['rsa']),bool),64,np.random.default_rng([17,zlib.crc32(cid.encode())]))
        ga=ga[mask.any(1)];gb=gb[mask.any(0)];target=target[:len(ga),:len(gb)]
        matrices={branch:pair_matrix(heads['p6c-control'],z['p6c-control'][i],ga,gb) for i,branch in enumerate(['bound','free'])}
        matrices['crystal']=target
        spectra.append(dict(id=cid,stratum=row['stratum'],Fv=l['Fv'],a=ga.tolist(),b=gb.tolist(),**spectral(matrices)))
        if l['Fv']:
            fa=np.flatnonzero(l['r']['side']==0);fb=np.flatnonzero(l['r']['side']==1)
            soft=pr.pair_targets(l['r'],np.repeat(fa,len(fb)),np.tile(fb,len(fa))).reshape(len(fa),len(fb))
            arrays[f'{index}/fv-y']=soft>.5
            for name in heads:arrays[f'{index}/fv-{name}']=pair_matrix(heads[name],z[name][1],fa,fb)
        records.append(dict(id=cid,key=index))
        if index%50==0:print(json.dumps(dict(base_scored=index+1,total=len(val))),flush=True)
    with (out/'native-scores.npz').open('xb') as f:np.savez_compressed(f,**arrays)
    atomic_json(out/'native-scores.json',dict(records=records,models={name:read(MODELS/name/'model.json')['params_sha256'] for name in heads}))
    atomic_json(out/'spectral-native.json',dict(records=spectra,cap=64,seed=17,k=[1,2,4,8],effective_rank='exp(entropy(normalised singular values))',
        orientation='free/bound pair logits; crystal soft(d)*min(dRSA); raw and complex-centred matrices',source_helpers={str(SCORER/name):digest(SCORER/name) for name in ['score_masked2.py','score_decoy.py']}))

def jax_to_numpy(tree):
    import jax
    return jax.tree.map(np.asarray,tree)

def model_scorer(tokens,heads,name):
    def score(cid,a,other,b,code,paired=False):
        za=tokens[cid][name][1,a];zb=tokens[other][name][1,b]
        if paired:return fast_logits(heads[name],za,zb)
        return fast_logits(heads[name],np.repeat(za,len(b),axis=0),np.tile(zb,(len(a),1))).reshape(len(a),len(b))
    score.pool=D['sigmoid']
    return score

def add_training_capture(spectra,layout,tokens,head):
    for row in spectra:
        if 'training' in row:continue
        cid=row['id'];a=np.asarray(row['a'],int);b=np.asarray(row['b'],int);r=layout[cid]['r']
        dr=np.clip(np.nan_to_num(r['rsa'][:,1]-r['rsa'][:,0],nan=0.),0,1)
        mats={name:pair_matrix(head,tokens[cid]['p6c-control'][i],a,b) for i,name in enumerate(['bound','free'])}
        mats['crystal']=pr.pair_targets(r,np.repeat(a,len(b)),np.tile(b,len(a))).reshape(len(a),len(b))*np.minimum(dr[a,None],dr[b][None,:])
        row['training']=training_capture(mats)
    return spectra

def baseline(out):
    out=Path(out);tokens,_=token_data(out);val=rows();V=[r['id'] for r in val];layout=layouts(pr.ResidueTable(ROOT/'runtime'),val)
    flagged={r['id'] for r in read(out/'leakage.json')['records'] if r['affected']}
    heads={name:jax_to_numpy(load(MODELS/name)[0]['aux_redge']) for name in ['p6c-control','p5-control']};result={}
    for scope,ids in [('all',V),('without_detected_overlap',[c for c in V if c not in flagged])]:
        result[scope]={}
        for name in heads:
            result[scope][name]=metrics(layout,ids,model_scorer(tokens,heads,name))
            print(json.dumps(dict(baseline=scope,model=name,metrics=result[scope][name])),flush=True)
    spectra=add_training_capture(read(out/'spectral-native.json')['records'],layout,tokens,heads['p6c-control'])
    atomic_json(out/'spectral-native-calibrated.json',dict(records=spectra))
    atomic_json(out/'model-diagnostics.json',dict(metrics=result,leakage_sha256=digest(out/'leakage.json')))

def descriptors(out,tokens):
    """Per-residue sufficient statistics of patch-level targets, no averaging bias."""
    stats={};npatches=defaultdict(int);reconstruction=[]
    for task in range(32):
        path=out/'orientations'/f'part-{task:03d}';info=read(path.with_suffix('.json'))
        with np.load(path.with_suffix('.npz')) as data:
            for row in info['records']:
                cid=row['cid'];n=len(tokens[cid]['aa']);k=row['key'];owner=data[f'{k}/owner'];y=np.stack([data[f'{k}/straight'],data[f'{k}/flipped']],axis=1).astype(np.float64)
                if cid not in stats:stats[cid]=dict(count=np.zeros(n),sum=np.zeros((n,2,80)),sumsq=np.zeros((n,2,80)),unit=np.zeros((n,2,80)))
                s=stats[cid];np.add.at(s['count'],owner,1);np.add.at(s['sum'],owner,y);np.add.at(s['sumsq'],owner,y*y)
                yn=y/np.maximum(np.linalg.norm(y,axis=-1,keepdims=True),1e-12);np.add.at(s['unit'],owner,yn)
                npatches[row['split']]+=len(owner);reconstruction.append({k:row[k] for k in ['id','cached_straight_rmse','cached_straight_max_error']})
    for s in stats.values():s['mean']=s['sum']/np.maximum(s['count'][:,None,None],1)
    return stats,dict(patches=dict(npatches),records=len(stats),residues=int(sum(np.sum(s['count']>0) for s in stats.values())),cached_straight_reconstruction=reconstruction)

def probes(out,tokens,meta,stats,layout):
    train=[cid for cid in stats if meta[cid]['split']=='train'];val=[cid for cid in stats if meta[cid]['split']=='val']
    predictions={};results={};weights={}
    def features(cid,arm):
        if arm=='type+RSA':return np.concatenate((tokens[cid]['aa'],np.nan_to_num(layout[cid]['r']['rsa'][:,1:2],nan=0.)),axis=1).astype(np.float64)
        return tokens[cid]['p6c-control'][0 if arm=='bound' else 1].astype(np.float64)
    # Baseline training rows use the same immutable residue table.
    table=pr.ResidueTable(ROOT/'runtime')
    for cid in train:layout[cid]=dict(r=table.row(cid))
    for arm in ['free','bound','type+RSA']:
        xx=np.concatenate([features(cid,arm) for cid in train]);ww=np.concatenate([stats[c]['count'] for c in train]);total=ww.sum()
        mean=(xx*ww[:,None]).sum(0)/total;scale=np.sqrt(((xx-mean)**2*ww[:,None]).sum(0)/total);scale=np.maximum(scale,1e-6)
        dim=xx.shape[1];xtx=np.zeros((dim+1,dim+1));xty=np.zeros((dim+1,160))
        for cid in train:
            x=np.c_[(features(cid,arm)-mean)/scale,np.ones(len(stats[cid]['count']))];s=stats[cid]
            xtx+=x.T@(x*s['count'][:,None]);xty+=x.T@s['sum'].reshape(len(x),160)
        penalty=np.eye(dim+1)*(.001*total);penalty[-1,-1]=0
        coef=np.linalg.solve(xtx+penalty,xty);weights[arm+'/coef']=coef;weights[arm+'/mean']=mean;weights[arm+'/scale']=scale
        predictions[arm]={}
        for cid in val:
            x=np.c_[(features(cid,arm)-mean)/scale,np.ones(len(stats[cid]['count']))]
            predictions[arm][cid]=(x@coef).reshape(len(x),2,80)
        results[arm]=dict(train_records=len(train),train_patches=int(total),ridge_alpha=.001,standardisation='training patch-weighted feature mean/std; intercept unpenalised',
                          selection='fixed alpha, no validation tuning')
    with (out/'ridge-weights.npz').open('xb') as f:np.savez_compressed(f,**weights)
    return predictions,results

def probe_metrics(ids,pred,stats):
    n=sum(stats[c]['count'].sum() for c in ids)
    if not n:return None
    sy=sum(stats[c]['sum'].sum(0) for c in ids);syy=sum(stats[c]['sumsq'].sum(0) for c in ids)
    sse=np.zeros((2,80));cos=np.zeros(2);res_sse=np.zeros((2,80));res_sy=np.zeros((2,80));res_syy=np.zeros((2,80));nres=0
    for cid in ids:
        p=pred[cid];s=stats[cid];sse+=(s['sumsq']-2*p*s['sum']+p*p*s['count'][:,None,None]).sum(0)
        pu=p/np.maximum(np.linalg.norm(p,axis=-1,keepdims=True),1e-12);cos+=(pu*s['unit']).sum((0,2))
        keep=s['count']>0;y=s['mean'][keep];res_sse+=np.square(p[keep]-y).sum(0);res_sy+=y.sum(0);res_syy+=(y*y).sum(0);nres+=int(keep.sum())
    denom=syy-sy*sy/n;r2=np.where(denom>1e-12,1-sse/np.maximum(denom,1e-12),np.nan)
    res_den=res_syy-res_sy*res_sy/nres;res_r2=np.where(res_den>1e-12,1-res_sse/np.maximum(res_den,1e-12),np.nan)
    return dict(records=len(ids),patches=int(n),mean_R2=np.nanmean(r2,axis=1).tolist(),R2_per_dim=r2.tolist(),mean_cosine=(cos/n).tolist(),orientation=['straight','flipped'],
        residue_mean_R2=np.nanmean(res_r2,axis=1).tolist(),residue_mean_R2_per_dim=res_r2.tolist(),represented_residues=nres)

def metrics(layout,V,score):
    ys=[];ss=[];macro=[];anchors=[];native={};contacts={}
    pool=getattr(score,'pool',lambda x:x)
    for cid in V:
        l=layout[cid];a,b=l['a'],l['b'];s=score(cid,a,cid,b,0);y=l['y']
        native[cid]=s;contacts[cid]=np.nonzero(l['soft']>.5)
        if not y.size:continue
        ys.append(y.ravel());ss.append(s.ravel())
        if y.any() and (~y).any():macro.append(D['binary_metrics'](y.ravel(),s.ravel())['average_precision'])
        ia=l['iface'][a];ib=l['iface'][b]
        yy=y[np.ix_(ia,ib)];sc=s[np.ix_(ia,ib)]
        for target,scores in [(yy,sc),(yy.T,sc.T)]:
            for lab,p in zip(target,scores):
                if lab.any() and (~lab).any():anchors.append(M['anchor_metrics'](p,lab)[0])
    if ys:
        y=np.concatenate(ys);s=np.concatenate(ss);ed={**D['binary_metrics'](y,s), 'pairs':len(y),'positive_rate':float(y.mean()),'macro_ap':float(np.mean(macro)) if macro else None}
    else:ed=dict(auroc=None,average_precision=None,pairs=0,macro_ap=None)
    strata=[layout[c]['stratum'] for c in V];uniprot=[layout[c]['uni'] for c in V];rng=np.random.default_rng(SEED)
    same=[M['same_stratum_partners'](i,strata,uniprot,rng,5) for i in range(len(V))]
    swap=[];wrong=[];swapab=[];different=[]
    def mean_surface(cid,code,other,othercode):
        a=layout[cid]['a' if code==0 else 'b'];b=layout[other]['a' if othercode==0 else 'b']
        return float(pool(score(cid,a,other,b,code)).mean()) if len(a) and len(b) else None
    for i,cid in enumerate(V):
        l=layout[cid];ai,bi=contacts[cid];rng=np.random.default_rng([SEED,i])
        if len(ai):
            true=float(pool(native[cid][ai,bi]).mean())
            for j in same[i]:
                other=V[j];ol=layout[other];code=1 if l['role'] is None or ol['role'] is None else (ol['role'] if l['role']==1 else 1-ol['role'])
                oi=contacts[other][code];patch=np.unique(ol['a' if code==0 else 'b'][oi])
                if not len(patch):continue
                bp=rng.choice(patch,len(ai));decoy=float(pool(score(cid,l['a'][ai],other,bp,0,paired=True)).mean())
                v=D['win'](true,decoy);swap.append(v)
                if l['stratum']=='Ab/Ag':swapab.append(v)
    rng=np.random.default_rng(SEED+1)
    hetero=[c for c in V if layout[c]['stratum']=='hetero']
    for cid in hetero:
        l=layout[cid];true=mean_surface(cid,0,cid,1)
        others=[c for c in hetero if c!=cid and layout[c]['uni'][1]!=l['uni'][1]]
        for other in rng.choice(others,min(5,len(others)),replace=False):
            decoy=mean_surface(cid,0,other,1)
            if true is not None and decoy is not None:different.append(D['win'](true,decoy))
    abag=[c for c in V if layout[c]['role'] is not None]
    for cid in abag:
        l=layout[cid];ab=l['role'];ag=1-ab;true=mean_surface(cid,ag,cid,ab)
        others=[c for c in abag if c!=cid and layout[c]['uni'][1-layout[c]['role']]!=l['uni'][ag]]
        for other in rng.choice(others,min(5,len(others)),replace=False):
            decoy=mean_surface(cid,ag,other,layout[other]['role'])
            if true is not None and decoy is not None:wrong.append(D['win'](true,decoy))
    def summary(a):return dict(value=float(np.mean(a)) if len(a) else None,n=len(a))
    return dict(records=len(V),contact=ed,within_anchor_auroc=summary(anchors),swap=summary(swap),AbAg_swap=summary(swapab),different_protein=summary(different),wrong_antibody=summary(wrong))

def final(out):
    out=Path(out);tokens,meta=token_data(out);val=rows();V=[r['id'] for r in val];layout=layouts(pr.ResidueTable(ROOT/'runtime'),val)
    stats,coverage=descriptors(out,tokens)
    coverage['by_split']={}
    for split in ['train','val']:
        ids=[cid for cid in stats if meta[cid]['split']==split]
        coverage['by_split'][split]=dict(records=len(ids),canonical_residues=sum(len(stats[c]['count']) for c in ids),
            patch_centre_residues=sum(int(np.sum(stats[c]['count']>0)) for c in ids),patches=coverage['patches'][split])
    coverage['all_validation_residues']=sum(meta[c]['n'] for c in V)
    coverage['all_validation_surface_residues']=sum(len(layout[c]['a'])+len(layout[c]['b']) for c in V)
    coverage['represented_validation_surface_residues']=sum(int(np.sum(stats[c]['count'][np.r_[layout[c]['a'],layout[c]['b']]]>0)) for c in stats if meta[c]['split']=='val')
    pred,probe=probes(out,tokens,meta,stats,layout)
    leak=read(out/'leakage.json');flagged={r['id'] for r in leak['records'] if r['affected']};common=[cid for cid in V if cid in stats]
    heads={name:jax_to_numpy(load(MODELS/name)[0]['aux_redge']) for name in ['p6c-control','p5-control']}
    def descriptor_score(data):
        def score(cid,a,other,b,code,paired=False):
            za=data[cid][a,code];zb=data[other][b,1-code]
            return -np.linalg.norm(za-zb,axis=1) if paired else -cdist(za,zb)
        return score
    teacher={cid:s['mean'] for cid,s in stats.items()}
    arms={name:model_scorer(tokens,heads,name) for name in heads};arms['MaSIF']=descriptor_score(teacher)
    arms.update({name+'-probe':descriptor_score(value) for name,value in pred.items()})
    # Identical actual residue pairs for every arm: intersect with observed
    # patch-centre residues, never impute a teacher descriptor for missing ones.
    restricted={}
    for cid in common:
        l=layout[cid];a=l['a'][stats[cid]['count'][l['a']]>0];b=l['b'][stats[cid]['count'][l['b']]>0]
        soft=pr.pair_targets(l['r'],np.repeat(a,len(b)),np.tile(b,len(a))).reshape(len(a),len(b))
        restricted[cid]={**l,'a':a,'b':b,'soft':soft,'y':soft>0}
    results={};probe_results={};cached=None
    if (out/'model-diagnostics.json').exists():
        cached=read(out/'model-diagnostics.json')
        if cached['leakage_sha256']!=digest(out/'leakage.json'):raise ValueError('baseline exclusion set changed')
    for scope,ids in [('all',V),('without_detected_overlap',[c for c in V if c not in flagged])]:
        results[scope]=dict(cached['metrics'][scope]) if cached else {name:metrics(layout,ids,arms[name]) for name in heads}
        ids=[c for c in common if c in set(ids)]
        results[scope]['common_MaSIF']={name:metrics(restricted,ids,fn) for name,fn in arms.items()}
        probe_results[scope]={name:probe_metrics(ids,pred[name],stats) for name in pred}
        probe_results[scope]['residue_identity_oracle_ceiling']=probe_metrics(ids,teacher,stats)
        if ids:
            true=np.concatenate([arms['MaSIF'](c,restricted[c]['a'],c,restricted[c]['b'],0).ravel() for c in ids])
            for name in pred:
                predicted=np.concatenate([arms[name+'-probe'](c,restricted[c]['a'],c,restricted[c]['b'],0).ravel() for c in ids])
                usable=np.std(true)>1e-12 and np.std(predicted)>1e-12
                probe_results[scope][name]['complementarity']=dict(pairs=len(true),
                    pearson=float(np.corrcoef(true,predicted)[0,1]) if usable else None,
                    spearman=float(spearmanr(true,predicted).statistic) if usable else None,
                    predicted_std=float(np.std(predicted)),teacher_std=float(np.std(true)))
    # Whole-Fv view: whole antibody and antigen, all residues, contact threshold
    # soft(d)>0.5, as score_fv.py. Free pass already preserves H-L edges.
    fv={};scores=np.load(out/'native-scores.npz');records=read(out/'native-scores.json')['records'];by={r['id']:r['key'] for r in records}
    for scope,ids in [('all',[c for c in V if layout[c]['Fv']]),('without_detected_overlap',[c for c in V if layout[c]['Fv'] and c not in flagged])]:
        fv[scope]={}
        for name in heads:
            yy=[scores[f'{by[c]}/fv-y'].ravel() for c in ids];ss=[scores[f'{by[c]}/fv-{name}'].ravel() for c in ids]
            fv[scope][name]=dict(records=len(ids),**(D['binary_metrics'](np.concatenate(yy),np.concatenate(ss)) if yy else dict(auroc=None,average_precision=None)))
            macro=[D['binary_metrics'](y,s)['auroc'] for y,s in zip(yy,ss)]
            fv[scope][name]['macro_auroc']=float(np.mean([x for x in macro if x is not None])) if any(x is not None for x in macro) else None
            # score_fv.py's exhaustive full-paratope / epitope controls. The
            # modern Fv units already include both antibody chains in one side.
            antigen_pool=[c for c in V if layout[c]['role'] is not None and (scope=='all' or c not in flagged)]
            patch={};contacts_fv={}
            for c in antigen_pool:
                l=layout[c];r=l['r'];keep=r['d']<4.+3.*np.log(2.);i=r['i'][keep];j=r['j'][keep]
                side=pr.interaction_sides(r);ab=l['role'];left=np.where(side[i]==ab,i,j);right=np.where(side[i]==ab,j,i)
                contacts_fv[c]=(left,right);patch[c]=np.unique(right)
            vary_ag=[];vary_ab=[]
            for c in ids:
                ca,cb=contacts_fv[c]
                if not len(ca):continue
                rng=np.random.default_rng([20261120,len(c),sum(map(ord,c))]);fn=arms[name]
                t=float(D['sigmoid'](fn(c,ca,c,cb,0,paired=True)).mean());wa=[];wb=[]
                uni=layout[c]['uni'][1]
                for other in antigen_pool:
                    if other==c or layout[other]['uni'][1-layout[other]['role']]==uni or not len(patch[other]):continue
                    b=rng.choice(patch[other],len(ca));d=float(D['sigmoid'](fn(c,ca,other,b,0,paired=True)).mean());wa.append(D['win'](t,d))
                for other in ids:
                    if other==c or layout[other]['uni'][1]==uni:continue
                    par=np.unique(contacts_fv[other][0])
                    if not len(par):continue
                    a=rng.choice(par,len(cb));d=float(D['sigmoid'](fn(other,a,c,cb,0,paired=True)).mean());wb.append(D['win'](t,d))
                if wa:vary_ag.append(float(np.mean(wa)))
                if wb:vary_ab.append(float(np.mean(wb)))
            fv[scope][name].update(vary_antigen=float(np.mean(vary_ag)) if vary_ag else None,vary_antibody=float(np.mean(vary_ab)) if vary_ab else None,
                vary_antigen_complexes=len(vary_ag),vary_antibody_complexes=len(vary_ab),threshold_A=float(4.+3.*np.log(2.)))
    spectra=add_training_capture(read(out/('spectral-native-calibrated.json' if (out/'spectral-native-calibrated.json').exists() else 'spectral-native.json'))['records'],layout,tokens,heads['p6c-control']);spectra_masif=[]
    for row in spectra:
        cid=row['id']
        if cid not in stats:continue
        a=np.asarray(row['a'],int);b=np.asarray(row['b'],int);a=a[stats[cid]['count'][a]>0];b=b[stats[cid]['count'][b]>0]
        matrices={name:pair_matrix(heads['p6c-control'],tokens[cid]['p6c-control'][i],a,b) for i,name in enumerate(['bound','free'])}
        r=layout[cid]['r'];dr=np.clip(np.nan_to_num(r['rsa'][:,1]-r['rsa'][:,0],nan=0.),0,1)
        matrices['crystal']=pr.pair_targets(r,np.repeat(a,len(b)),np.tile(b,len(a))).reshape(len(a),len(b))*np.minimum(dr[a,None],dr[b][None,:])
        matrices['MaSIF']=arms['MaSIF'](cid,a,cid,b,0)
        spectra_masif.append(dict(id=cid,stratum=row['stratum'],Fv=row['Fv'],a=a.tolist(),b=b.tolist(),**spectral(matrices)))
    def spectral_summary(records):
        result={}
        for scope,ids in [('all',set(V)),('without_detected_overlap',set(V)-flagged)]:
            result[scope]={}
            for cls in ['all','hetero','homo','Ab/Ag','Fv']:
                selected=[r for r in records if r['id'] in ids and (cls=='all' or r['stratum']==cls or cls=='Fv' and r['Fv'])]
                entry=dict(records=len(selected))
                for treatment in ['raw','centred','training']:
                    entry[treatment]={}
                    for field in ['effective_rank','capture']:
                        keys={k for r in selected for k in r[treatment][field]}
                        entry[treatment][field]={}
                        for key in sorted(keys):
                            vals=[r[treatment][field].get(key) for r in selected];vals=[v for v in vals if v is not None]
                            entry[treatment][field][key]=dict(mean=float(np.mean(vals)) if vals else None,n=len(vals))
                result[scope][cls]=entry
        return result
    atomic_json(out/'diagnostics.json',serialisable(dict(metrics=results,whole_Fv=fv,probe=probe_results,probe_protocol=probe,descriptor_coverage=coverage,
        spectral_native=spectral_summary(spectra),spectral_common_MaSIF=spectral_summary(spectra_masif),
        pair_protocol='Native: cross-side free-RSA>=0.1, crystal min-heavy-atom d<=10 A; within: both-side interface anchors with positive and negative interface candidates. Contact swap: soft(d)>0.5. All variants share actual pairs and draws within each cohort.',
        source_helpers=[str(SCORER/'score_masked2.py'),str(REPO/'experiments/4_backbone/scripts/pool-v5/fv-check/score_fv.py')],
        incomplete_reference_sequences=not leak['sequence_audit_complete'])))
    atomic_json(out/'spectral-masif-records.json',dict(records=spectra_masif))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['base','baseline','final']);p.add_argument('--out',required=True);p.add_argument('--workers',type=int,default=16)
    a=p.parse_args();require_compute(threads=a.workers);globals()[a.phase](Path(a.out))
