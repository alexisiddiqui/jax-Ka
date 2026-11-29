"""Freeze exact gate partner choices and p6c pooling before consensus scoring."""
import argparse,json,os
from pathlib import Path
import numpy as np
from pkabench.runtime import atomic_json,require_compute
from pkatrain import production_residue as pr
from pkatrain.production_inputs import BackboneTable
from pkanet.allres import load
from diagnose import read,rows,layouts,ROOT,MODELS,M,D,fast_logits,jax_to_numpy
from residue_centres import covered_tokens


def pair_key(cid,role,other,orole):
    sides=sorted([(cid,role),(other,orole)])
    return [sides[0][0],sides[0][1],sides[1][0],sides[1][1]]


def main(root,out):
    units=read(out/'surfaces.json')['units'];ids=sorted({r['cid'] for r in units});index={c:{r['role']:r for r in units if r['cid']==c} for c in ids}
    tokens,_=covered_tokens(root,set(ids));table=pr.ResidueTable(ROOT/'runtime');layout=layouts(table,[r for r in rows() if r['id'] in ids]);head=jax_to_numpy(load(MODELS/'p6c-control')[0]['aux_redge'])
    backbone=BackboneTable(ROOT/'runtime','pinder');native={};pose={};surfaces={};contacts={}
    for cid in ids:
        l=layout[cid];r=l['r'];a,b=l['a'],l['b'];y=l['soft']>.5;ia,ib=np.nonzero(y);contacts[cid]=(a[ia],b[ib]);ab=index[cid]['Ab']['side'];ag=1-ab
        ca,cb=contacts[cid];ab_contact=ca if ab==0 else cb;ag_contact=cb if ab==0 else ca
        z=tokens[cid]['p6c-control'][1];logits=fast_logits(head,np.repeat(z[a],len(b),axis=0),np.tile(z[b],(len(a),1))).reshape(len(a),len(b));p=D['sigmoid'](logits)
        edge=np.zeros(len(r['rsa']));edge[a]=p.max(1);edge[b]=p.max(0);label=np.zeros(len(edge),bool)
        use=r['d']<4+3*np.log(2);label[r['i'][use]]=True;label[r['j'][use]]=True
        native[cid]=dict(p6c_interface=edge.tolist(),label=label.tolist(),eval=np.r_[a,b].tolist())
        bb=backbone(cid)[:,3:6];side=pr.interaction_sides(r);pose[cid]=dict(n=len(r['rsa']),ab_CA=bb[np.flatnonzero(label&(side==ab))].tolist(),ag_CA=bb[np.flatnonzero(label&(side==ag))].tolist())
        surfaces[cid]=dict(Ab=np.flatnonzero((np.nan_to_num(r['rsa'][:,1],nan=0)>=.1)&(side==ab)),Ag=np.flatnonzero((np.nan_to_num(r['rsa'][:,1],nan=0)>=.1)&(side==ag)),ab_contact=ab_contact,ag_contact=ag_contact)
    def score(c,a,d,b):
        if not len(a) or not len(b):return None
        return float(D['sigmoid'](fast_logits(head,tokens[c]['p6c-control'][1,a],tokens[d]['p6c-control'][1,b])).mean())
    def cross(c,a,d,b):
        return score(c,np.repeat(a,len(b)),d,np.tile(b,len(a)))
    excluded={r['id'] for r in read(root/'leakage.json')['records'] if r['affected']};events={};required={tuple(pair_key(c,'Ab',c,'Ag')) for c in ids}
    for scope,V in [('all',ids),('without_detected_overlap',[c for c in ids if c not in excluded])]:
        group=[];strata=[layout[c]['stratum'] for c in V];uni=[layout[c]['uni'] for c in V];rng=np.random.default_rng(20261031)
        same=[M['same_stratum_partners'](i,strata,uni,rng,5) for i in range(len(V))]
        def event(kind,cid,role,other,orole,t,d):
            if t is None or d is None:return
            pk=pair_key(cid,role,other,orole);required.add(tuple(pk));group.append(dict(kind=kind,id=cid,pair=pk,p6c_true=t,p6c_decoy=d,p6c_win=D['win'](t,d)))
        # score_masked2.comparisons: exact canonical-side contact anchors, seed,
        # same-stratum choices, fallback role code, and decoy patch draws.
        for i,cid in enumerate(V):
            l=layout[cid];ca,cb=contacts[cid]
            if not len(ca):continue
            t=score(cid,ca,cid,cb);rng=np.random.default_rng([20261031,i]);native_role=next(role for role,r in index[cid].items() if r['side']==0)
            for j in same[i]:
                other=V[j];ri,rj=l['role'],layout[other]['role'];code=1 if ri is None or rj is None else (rj if ri==1 else 1-rj)
                patch=np.unique(contacts[other][code]);bp=rng.choice(patch,len(ca));d=score(cid,ca,other,bp);decoy_role=next(role for role,r in index[other].items() if r['side']==code)
                event('swap',cid,native_role,other,decoy_role,t,d)
                if ri is not None and rj is not None:event('abag_swap_role_matched',cid,native_role,other,decoy_role,t,d)
        # score_masked2.comparisons wrong-Ab branch: same eligible ROLE cohort,
        # full-surface mean sigmoid pooling, same antigen-UniProt exclusion.
        rng=np.random.default_rng(20261032);abag=[c for c in V if layout[c]['role'] is not None]
        for cid in abag:
            t=cross(cid,surfaces[cid]['Ag'],cid,surfaces[cid]['Ab']);uni_ag=layout[cid]['uni'][1-layout[cid]['role']]
            others=[c for c in abag if c!=cid and layout[c]['uni'][1-layout[c]['role']]!=uni_ag]
            for other in rng.choice(others,min(5,len(others)),replace=False):event('wrong_antibody',cid,'Ag',other,'Ab',t,cross(cid,surfaces[cid]['Ag'],other,surfaces[other]['Ab']))
        # score_fv.py full-paratope/full-epitope constructions applied to the
        # covered other-Ab/Ag panel. Fv results themselves stay NA: no H+L mesh.
        for cid in V:
            l=layout[cid];ab=index[cid]['Ab']['side'];uni_ag=l['uni'][1-ab];ca=surfaces[cid]['ab_contact'];cb=surfaces[cid]['ag_contact']
            if not len(ca):continue
            t=score(cid,ca,cid,cb);rng=np.random.default_rng([20261120,len(cid),sum(map(ord,cid))])
            for other in V:
                other_ab=index[other]['Ab']['side']
                if other==cid or layout[other]['uni'][1-other_ab]==uni_ag:continue
                patch=np.unique(surfaces[other]['ag_contact'])
                if not len(patch):continue
                chosen=rng.choice(patch,len(ca));event('vary_antigen',cid,'Ab',other,'Ag',t,score(cid,ca,other,chosen))
            for other in V:
                other_ab=index[other]['Ab']['side']
                if other==cid or layout[other]['uni'][1-other_ab]==uni_ag:continue
                patch=np.unique(surfaces[other]['ab_contact'])
                if not len(patch):continue
                chosen=rng.choice(patch,len(cb));event('vary_antibody',cid,'Ag',other,'Ab',t,score(other,chosen,cid,cb))
        events[scope]=group
        print(json.dumps(dict(scope=scope,records=len(V),events=len(group))),flush=True)
    required=sorted(required);atomic_json(out/'gate-plan.json',dict(ids=ids,eligible_ids=dict(all=ids,without_detected_overlap=[c for c in ids if c not in excluded]),pairs=required,events=events,native=native,pose=pose,
        source_definitions=['experiments/4_backbone/scripts/quartet-rank/v1/score_masked2.py:252-318','experiments/4_backbone/scripts/pool-v5/fv-check/score_fv.py:100-125'],
        rules='Frozen native/decoy identities and original p6c anchor/patch draws, exclusions and pooling. Consensus matches the complete corresponding surfaces, without using native interface labels as scoring inputs. Legacy swap fallback pairs can be same-role; separately report exact known-role Ab/Ag swap subset. Vary tests are the covered-other-Ab/Ag analogue of the Fv construction, not whole-Fv results.'))
    print(json.dumps(dict(required_pairs=len(required))),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--out',required=True);a=p.parse_args();require_compute(threads=int(os.environ['SLURM_CPUS_PER_TASK']),allow_comp1400=True);main(Path(a.root),Path(a.out))
