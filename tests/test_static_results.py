"""End-to-end statistical smoke test with independent, perfectly separated scores."""
import json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments/4_backbone/scripts/edge-spectral/v1'))
from static_results import eval_candidate


def test_complex_bootstrap_matches_known_rank_contact_and_pose_differences(tmp_path):
    ids=['case0','case1'];pairs=[['case0','Ab','case0','Ag'],['case1','Ab','case1','Ag'],['case0','Ab','case1','Ag'],['case0','Ag','case1','Ab']]
    methods=[['C3-k5',kind,kernel,pass_id] for kind,kernel in [('spectral','n1-s2'),('ransac','r1.5')] for pass_id in [1,2]]
    info=dict(ids=ids,pairs=pairs,methods=methods);(tmp_path/'collected-primary.json').write_text(json.dumps(info));events=[]
    for i,c in enumerate(ids):
        for gate in ['vary_antibody','vary_antigen','abag_swap_role_matched','wrong_antibody','swap']:events.append(dict(id=c,kind=gate,pair=pairs[2+i],p6c_win=1))
    plan=dict(ids=ids,pairs=pairs,eligible_ids=dict(all=ids,without_detected_overlap=ids),events=dict(all=events,without_detected_overlap=events));(tmp_path/'gate-plan.json').write_text(json.dumps(plan))
    score=np.zeros((4,3,4,4));score[:,0,:2]=2;score[:,0,2:]=1;score[:,1:,:2]=1;score[:,1:,2:]=2
    label=np.array([1,0,1,0]*2,bool);ss=np.array([.9,.1,.8,.2]*2);iface=np.stack([ss,1-ss,1-ss]);iface=np.broadcast_to(iface,(4,3,8));pose=np.zeros((4,3,2,8));pose[:,0,:,0]=1;pose[:,1:,:,0]=10;pose[:,0,:,1:3]=1
    np.savez(tmp_path/'collected-primary.npz',score=score,interface=iface,pose=pose,offset=np.array([0,4,8]),labels=label,p6c_interface=ss,participation=np.ones((4,3,4,2)))
    eval_candidate(tmp_path,'primary','C3-k5',50);result=json.loads((tmp_path/'evaluations/primary-C3-k5.json').read_text())
    for row in result['ranking']:
        assert row['real']['value']==1 and row['shuffle']['value']==0 and row['geometry']['value']==0
        assert row['delta']['p6c']==dict(value=0,ci95=[0,0]);assert row['delta']['shuffle']==dict(value=1,ci95=[1,1])
    for row in result['interface']:
        for metric in ['contact_auroc','contact_ap','macro_auroc','macro_ap']:assert row['metrics'][metric]['real']['value']==1 and row['metrics'][metric]['delta']['p6c']==dict(value=0,ci95=[0,0])
        assert row['metrics']['contact_auroc']['delta']['shuffle']==dict(value=1,ci95=[1,1])
    for row in result['pose']:
        if row['control']=='real':assert row['delta']['shuffle']['within5']==dict(value=1,ci95=[1,1])
        if row['control']=='pass_comparison':assert row['pass2_only']==0 and row['pass1']==2
