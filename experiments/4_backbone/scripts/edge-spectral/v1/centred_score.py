"""Residue-centred teacher, matched shuffle and exact complex bootstrap CIs."""
import argparse,json,os,zlib
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.spatial.distance import cdist
from pkabench.runtime import atomic_json,require_compute
from pkatrain import production_residue as pr
from pkanet.allres import load
from diagnose import read,serialisable,rows,layouts,ROOT,MODELS,D,M,fast_logits,jax_to_numpy,SEED
from residue_centres import covered_tokens


def double_centre(a):return a-a.mean(1,keepdims=True)-a.mean(0,keepdims=True)+a.mean()


def matched_permutation(aa,rsa,seed):
    """Within unit: type x exposure-bin cyclic derangement; singletons unchanged."""
    rng=np.random.default_rng(seed);perm=np.arange(len(aa));bins=np.digitize(rsa,[.25,.5,.75])
    for a,b in sorted(set(zip(aa.tolist(),bins.tolist()))):
        idx=np.flatnonzero((aa==a)&(bins==b))
        if len(idx)>1:
            order=rng.permutation(idx);perm[order]=np.roll(order,1)
    return perm


def distances(a,b):return (cdist(a[:,0],b[:,1])+cdist(a[:,1],b[:,0]))/2

def win(a,b):return .5 if abs(a-b)<1e-10 else float(a>b)


def ratio_bootstrap(values,weights):
    x=np.asarray([v[0] for v in values],float);n=np.asarray([v[1] for v in values],float)
    den=weights@n;return np.divide(weights@x,den,out=np.full(len(weights),np.nan),where=den>0)


def contact_bootstrap(labels,scores,weights):
    """Exact pooled AUROC/AP under complex multiplicities, including score ties.

    AUROC is a weighted positive-complex x negative-complex U matrix. AP only
    needs cumulative counts at score-tie groups containing positives. Never
    resample residues or treat pair/anchor observations as independent units.
    """
    n=len(labels);pos=[s[y] for y,s in zip(labels,scores)];neg=[np.sort(s[~y]) for y,s in zip(labels,scores)]
    u=np.zeros((n,n))
    for i,p in enumerate(pos):
        for j,m in enumerate(neg):u[i,j]=(np.searchsorted(m,p,side='left')+np.searchsorted(m,p,side='right')).sum()/2
    np_=np.array(list(map(len,pos)));nn=np.array(list(map(len,neg)));den=(weights@np_)*(weights@nn)
    auc=np.divide(np.sum((weights@u)*weights,axis=1),den,out=np.full(len(weights),np.nan),where=den>0)
    y=np.concatenate(labels);s=np.concatenate(scores);owner=np.concatenate([np.full(len(l),i) for i,l in enumerate(labels)])
    order=np.argsort(-s,kind='stable');y=y[order];s=s[order];owner=owner[order]
    ends=np.r_[np.flatnonzero(np.diff(s)!=0),len(s)-1];tp=np.cumsum(y)[ends];events=ends[np.diff(np.r_[0,tp])>0]
    cp=np.empty((len(events),n));ct=np.empty_like(cp)
    for i in range(n):
        own=owner==i;cp[:,i]=np.cumsum(own&y)[events];ct[:,i]=np.cumsum(own)[events]
    dp=np.diff(np.vstack([np.zeros((1,n)),cp]),axis=0);ap=np.empty(len(weights))
    for start in range(0,len(weights),128):
        w=weights[start:start+128].T;cum=cp@w;count=ct@w;increment=dp@w;total=np_@w
        ap[start:start+128]=np.sum(increment*np.divide(cum,count,out=np.zeros_like(cum),where=count>0),axis=0)/np.maximum(total,1)
    return dict(contact_auroc=auc,contact_ap=ap)


def evaluate(root,out,bootstraps):
    info=read(out/'residue-centred.json');records={r['id']:r for r in info['records'] if r['split']=='val'}
    tokens,meta=covered_tokens(root,set(records));table=pr.ResidueTable(ROOT/'runtime');val=[r for r in rows() if r['id'] in records]
    layout=layouts(table,val);V=[r['id'] for r in val];targets={};baseline={}
    with np.load(out/'residue-centred.npz') as a,np.load(out/'centred-ridge-predictions.npz') as b:
        for cid,row in records.items():targets[cid]=a[f"{row['key']}/target"].copy();baseline[cid]=b[f"{row['key']}/type+RSA"].copy()
    perms={};shuffle=[]
    for cid in V:
        l=layout[cid];valid=np.isfinite(targets[cid]).all((1,2))
        for code,key in [(0,'a'),(1,'b')]:
            idx=l[key][valid[l[key]]];l[key]=idx;r=l['r'];aa=tokens[cid]['aa'][idx].argmax(1)
            p=matched_permutation(aa,r['rsa'][idx,1],[17,zlib.crc32(cid.encode()),code]);perms[cid,code]=p
            shuffle.append(dict(id=cid,side=code,residues=len(idx),moved=int(np.sum(p!=np.arange(len(p))))))
        a,b=l['a'],l['b'];l['soft']=pr.pair_targets(l['r'],np.repeat(a,len(b)),np.tile(b,len(a))).reshape(len(a),len(b));l['y']=l['soft']>.5
    head=jax_to_numpy(load(MODELS/'p6c-control')[0]['aux_redge']);cache={}
    names=['teacher','teacher_dc','shuffle','shuffle_dc','type+RSA','type+RSA_dc','p6c-control']
    def matrices(cid,code,other,oc):
        key=(cid,code,other,oc)
        if key in cache:return cache[key]
        a=layout[cid]['a' if code==0 else 'b'];b=layout[other]['a' if oc==0 else 'b']
        t=-distances(targets[cid][a],targets[other][b]);base=-distances(baseline[cid][a],baseline[other][b])
        s=t[np.ix_(perms[cid,code],perms[other,oc])];z=tokens[cid]['p6c-control'][1,a];zz=tokens[other]['p6c-control'][1,b]
        edge=fast_logits(head,np.repeat(z,len(b),axis=0),np.tile(zz,(len(a),1))).reshape(len(a),len(b))
        value=dict(teacher=t,teacher_dc=double_centre(t),shuffle=s,shuffle_dc=double_centre(s),**{'type+RSA':base,'type+RSA_dc':double_centre(base),'p6c-control':edge})
        cache[key]=value;return value
    def pooled(name,m):
        return D['sigmoid'](m) if name=='p6c-control' else m
    flagged={r['id'] for r in read(root/'leakage.json')['records'] if r['affected']};result={};details={};comparisons={}
    for scope,ids in [('all',V),('without_detected_overlap',[c for c in V if c not in flagged])]:
        per={name:{c:{field:[0.,0] for field in ['within_anchor_auroc','swap','AbAg_swap','wrong_antibody']} for c in ids} for name in names}
        native={};labels=[];scored={name:[] for name in names};contacts={}
        for cid in ids:
            l=layout[cid];native[cid]=matrices(cid,0,cid,1);y=l['y'];labels.append(y.ravel());contacts[cid]=np.nonzero(y)
            ia=l['iface'][l['a']];ib=l['iface'][l['b']]
            for name in names:
                scores=native[cid][name];scored[name].append(scores.ravel());yy=y[np.ix_(ia,ib)];ss=scores[np.ix_(ia,ib)];values=[]
                for lab,m in [(yy,ss),(yy.T,ss.T)]:
                    for row,s in zip(lab,m):
                        if row.any() and (~row).any():values.append(M['anchor_metrics'](s,row)[0])
                per[name][cid]['within_anchor_auroc']=[float(np.sum(values)),len(values)]
        rng=np.random.default_rng(SEED);same=[M['same_stratum_partners'](i,[layout[c]['stratum'] for c in ids],[layout[c]['uni'] for c in ids],rng,5) for i in range(len(ids))]
        for i,cid in enumerate(ids):
            l=layout[cid];ai,bi=contacts[cid];rng=np.random.default_rng([SEED,i])
            if not len(ai):continue
            for j in same[i]:
                other=ids[j];ol=layout[other];code=1 if l['role'] is None or ol['role'] is None else (ol['role'] if l['role']==1 else 1-ol['role'])
                patch=np.unique(contacts[other][code]);bp=rng.choice(patch,len(ai));decoy=matrices(cid,0,other,code)
                for name in names:
                    value=win(float(pooled(name,native[cid][name][ai,bi]).mean()),float(pooled(name,decoy[name][ai,bp]).mean()))
                    for field in ['swap','AbAg_swap']:per[name][cid][field][0]+=value;per[name][cid][field][1]+=1
        rng=np.random.default_rng(SEED+1);abag=[c for c in ids if layout[c]['role'] is not None]
        for cid in abag:
            l=layout[cid];ab=l['role'];ag=1-ab
            others=[c for c in abag if c!=cid and layout[c]['uni'][1-layout[c]['role']]!=l['uni'][ag]]
            true=matrices(cid,ag,cid,ab)
            for other in rng.choice(others,min(5,len(others)),replace=False):
                decoy=matrices(cid,ag,other,layout[other]['role'])
                for name in names:
                    # Double centring makes every whole-surface mean zero.
                    value=.5 if name.endswith('_dc') else win(float(pooled(name,true[name]).mean()),float(pooled(name,decoy[name]).mean()))
                    per[name][cid]['wrong_antibody'][0]+=value;per[name][cid]['wrong_antibody'][1]+=1
        weights=np.random.default_rng([20261123,len(ids)]).multinomial(len(ids),np.full(len(ids),1/len(ids)),size=bootstraps)
        weights=np.vstack([np.ones(len(ids),int),weights]);boots={};result[scope]={};comparisons[scope]={}
        for name in names:
            boots[name]=contact_bootstrap(labels,scored[name],weights);point=D['binary_metrics'](np.concatenate(labels),np.concatenate(scored[name]))
            assert abs(boots[name]['contact_auroc'][0]-point['auroc'])<1e-10
            assert abs(boots[name]['contact_ap'][0]-point['average_precision'])<1e-10
            for field in ['within_anchor_auroc','swap','AbAg_swap','wrong_antibody']:boots[name][field]=ratio_bootstrap([per[name][c][field] for c in ids],weights)
            result[scope][name]=dict(records=len(ids),pairs=sum(map(len,labels)),**{field:float(value[0]) if np.isfinite(value[0]) else None for field,value in boots[name].items()},counts={field:int(sum(per[name][c][field][1] for c in ids)) for field in ['within_anchor_auroc','swap','AbAg_swap','wrong_antibody']})
        for name in ['teacher','teacher_dc']:
            comparisons[scope][name]={}
            for control in [('shuffle_dc' if name.endswith('_dc') else 'shuffle'),'p6c-control',('type+RSA_dc' if name.endswith('_dc') else 'type+RSA')]:
                comparisons[scope][name][control]={field:dict(difference=float(boots[name][field][0]-boots[control][field][0]),ci95=np.nanquantile((boots[name][field]-boots[control][field])[1:],[.025,.975]).tolist()) for field in boots[name]}
        details[scope]=per
        print(json.dumps(dict(scope=scope,metrics=result[scope],comparisons=comparisons[scope])),flush=True)
    passed={}
    for name,controls in comparisons['without_detected_overlap'].items():
        shuffle_name='shuffle_dc' if name.endswith('_dc') else 'shuffle'
        passed[name]=[field for field in ['within_anchor_auroc','swap'] if controls[shuffle_name][field]['ci95'][0]>0]
    atomic_json(out/'teacher-score.json',serialisable(dict(metrics=result,comparisons=comparisons,per_complex=details,matched_shuffle=shuffle,bootstrap_replicates=bootstraps,
        decision=dict(passes=any(passed.values()),passing_tests=passed,gate='95% complex-bootstrap CI for teacher minus matched shuffle excludes zero positively on within-anchor AUROC or swap, on the 33-record detected-overlap-excluded cohort'),
        protocol='Contacts soft(d)>0.5 (d<4+3ln2 A); within candidate interface pools remain distance<=10A as historical scorer; same native pairs and decoy draws in each arm; raw teacher score=-symmetrised distance; double centring within each native/decoy unit-pair matrix; p6c pools sigmoid logits; DC whole-surface wrong-antibody is algebraically 0.5')))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--out',required=True);p.add_argument('--bootstraps',type=int,default=2000);a=p.parse_args()
    require_compute(threads=int(os.environ['SLURM_CPUS_PER_TASK']),allow_comp1400=True);evaluate(Path(a.root),Path(a.out),a.bootstraps)
