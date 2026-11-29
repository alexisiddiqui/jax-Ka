"""Independent full admitted-record label/coordinate/mask and graph verification."""
from concurrent.futures import ProcessPoolExecutor
import collections,io,json,os,tempfile,traceback
from pathlib import Path
import numpy as np
from pkabench.runtime import require_compute,atomic_json,digest
from pkatrain.augmentation_store import AugmentationStore
from pkatrain.production_graphs import ProductionStore
from pkabench.sabdab_repair import atomkey,load_frame,positions_numbering,is_short
from pkabench.sabdab_labels import export_states,source_evidence
from sabdab_v7_native_scope import atom_signature
from sabdab_v7_teacher_context import normalise_pdb
from sabdab_v7_repair_build import AUDIT,H,read
from sabdab_v7_repair_v2_finalize import ROOT,V1,TierStore
AugmentationStore=TierStore

NEW=NATIVE=GRAPHS=MROWS=None


def initialise(new,native,graphs,cpus):
    global NEW,NATIVE,GRAPHS,MROWS
    import multiprocessing
    i=(multiprocessing.current_process()._identity[-1]-1)%len(cpus);os.sched_setaffinity(0,{cpus[i]})
    NEW=AugmentationStore(new);NATIVE=AugmentationStore(native);GRAPHS=ProductionStore(graphs)
    MROWS={r['id']:r for r in read(Path(graphs).parent/'manifest-v1.json')['records']}


def one(row):
    uid=row['unit_id'];result=dict(unit_id=uid,status='failed')
    if NEW.by_id[uid]['summary']['repair_tier']=='native':
        # Native has independent byte proofs for prepared, teacher and graph frames.
        summary=NEW.by_id[uid]['summary']
        assert summary['source_frame_sha256']==NEW.by_id[uid]['sha256']
        raw=GRAPHS.raw(row['id'])
        assert all(np.isfinite(v).all() for v in raw.values() if v.dtype.kind=='f')
        return dict(result,status='passed',observed_heavy_rmsd_A=0.,queries=len(raw['query_residue']),modelled_residues=0,native_byte_fallback=True)
    try:
        from jaxpropka.topology import load_topology
        frame=NEW.raw(uid);md=frame['metadata'];atoms,_=load_frame(frame)
        from sabdab_v7_pkai_build import validate_labels
        validate_labels(md['labels'])
        old=NATIVE.raw(uid);native,omd=load_frame(old)
        if omd['evidence'] is None:
            omd['evidence'],_,_,_=source_evidence({},load_topology(native,gap_policy='cap',freeze_disulfides=True),omd['structure'],source_cif_bytes=old['arrays']['source_cif'].tobytes())
        native,renumber=positions_numbering(native,omd)
        assert atom_signature(atoms)==md['label_structure_sha256']==md['result']['repaired_coordinate_sha256']
        assert md['result']['prepared_native_frame_sha256']==NATIVE.by_id[uid]['sha256']
        assert md['structure']['side_by_chain']==omd['structure']['side_by_chain']
        assert md['structure']['source_cif_sha256']==omd['structure']['source_cif_sha256']
        assert md['result']['operational_role']==row['operational_role']==omd['result']['operational_role']
        assert {'train':'train','test':'validation'}[md['structure']['native_source_split']]==row['operational_role']
        before={atomkey(a):a for a in native};after={atomkey(a):a for a in atoms}
        assert before.keys()<=after.keys()
        assert all(str(after[k].res_name)==str(a.res_name) for k,a in before.items())
        delta=np.asarray([after[k].coord-a.coord for k,a in before.items()]);rmsd=float(np.sqrt(np.mean(np.sum(delta**2,axis=1))))
        assert rmsd<=.2 and abs(rmsd-md['result']['qc']['observed_heavy_rmsd_A'])<.0001
        qc=md['result']['qc']
        if 'flanking_residue_rmsd_A' in qc:
            flanks={tuple(k) for k in qc['flanking_residues']}
            fd=np.asarray([after[k].coord-before[k].coord for k in before if k[:3] in flanks])
            fr=float(np.sqrt(np.mean(np.sum(fd**2,axis=1)))) if len(fd) else 0.
            assert fr<=1. and abs(fr-qc['flanking_residue_rmsd_A'])<.0001
        original_res={k[:3] for k in before};current_res={k[:3] for k in after};new_res=current_res-original_res
        allowed={(d['chain'],p,'') for d in omd['evidence']['defects'] if is_short(d) for p in range(d['start'],d['end']+1)}
        assert new_res==(set() if NEW.by_id[uid]['summary']['repair_tier']=='sidechain_only' else allowed) if md['result']['repair_needed'] else not new_res
        provenance={(r['chain'],r['number'],r['insertion']):r for r in md['residue_provenance']}
        assert provenance.keys()==current_res
        from pkabench.sabdab_labels import GROUP_ATOMS
        added_by_res=collections.defaultdict(set)
        for key in after.keys()-before.keys():added_by_res[key[:3]].add(key[3])
        for k,r in provenance.items():
            added=added_by_res[k]
            assert set(r['added_atoms'])==added
            assert r['provenance']==('modelled_residue' if k not in original_res else 'rebuilt_sidechain' if added else 'native')
        assert md['evidence']['defects']==[d for d in omd['evidence']['defects'] if d['kind']!='missing_atoms' and (NEW.by_id[uid]['summary']['repair_tier']=='sidechain_only' or not is_short(d))]
        assert md['evidence']['components']==omd['evidence']['components']
        assert md['evidence']['components_without_heavy_atoms']==omd['evidence']['components_without_heavy_atoms']
        old_sites={(s['chain'],renumber[(s['chain'],s['resnum'],s['icode'])],'',s['group']):s for s in omd['sites']}
        new_sites={(s['chain'],s['resnum'],s['icode'],s['group']):s for s in md['sites']}
        original_incomplete={(r['key'][0],r['label_seq_id'],'') for r in omd['evidence']['atoms'] if r['missing_atoms']}
        for k,s in old_sites.items():
            if s['gap_rule'] in ('near_long_gap','untested_long_gap'):
                assert not new_sites[k]['train_mask'] and not new_sites[k]['eval_mask']
            if s['group']=='CYS' and s['functional_atoms_complete'] and not s['eligible'] and k[:3] not in original_incomplete:
                assert not new_sites[k]['train_mask'] and not new_sites[k]['eval_mask']
        for s in md['sites']:
            r=provenance[(s['chain'],s['resnum'],s['icode'])]
            assert s['provenance']==r['provenance']
            assert s['functional_atoms_rebuilt']==bool(set(r['added_atoms'])&set(GROUP_ATOMS[s['group']]))
            assert s['modelled_residue']==(r['provenance']=='modelled_residue')
            if s['group']=='ARG':assert not s['train_mask'] and not s['eval_mask']
            nearest=s['nearest_component_by_class'].get('untyped_nonprotein')
            if nearest is not None and nearest<30:assert not s['train_mask'] and not s['eval_mask']
        top=load_topology(atoms,gap_policy='cap',freeze_disulfides=True)
        side=np.asarray([0 if md['structure']['side_by_chain'][k.chain]=='A' else 1 for k in top.keys],np.int8)
        assert np.array_equal(side,frame['arrays']['side'])
        real={(r['chain'],r['number'],r['insertion'],r['group']) for r in md['true_termini']}
        for key in after.keys()-before.keys():
            if key[3]=='OXT':assert (*key[:3],'CTERM') in real,'Artificial cap oxygen survived teacher export'
        keymap={(k.chain,k.number,k.insertion):(k.chain,k.number,k.insertion) for k in top.keys}
        with tempfile.TemporaryDirectory(prefix='sab-repair-verify-') as tmp:
            mapping=export_states(top,md['structure'],real,Path(tmp))
            assert mapping==md['request']['mappings']
            for state in ['AB','A','B']:
                fresh=normalise_pdb((Path(tmp)/(state+'.pdb')).read_text(),mapping[state],keymap)
                labelled=normalise_pdb(frame['arrays']['teacher_pdb_'+state].tobytes().decode(),mapping[state],keymap)
                assert fresh==labelled
        raw=GRAPHS.raw(row['id']);mask='train_mask' if row['operational_role']=='train' else 'eval_mask'
        sites=[s for s in md['sites'] if s[mask]]
        labelmap={state:{tuple(v[:4]):v[4] for v in values} for state,values in md['labels']['pkai'].items()}
        targets=[]
        for s in sites:
            k=(s['chain'],s['resnum'],s['icode'],s['group']);targets.append((labelmap['AB'][k],labelmap[s['partner']][k]))
        assert np.array_equal(raw['targets'],np.asarray(targets,np.float32).T)
        from jaxpropka.parameters import GROUPS
        lookup={(k.chain,k.number,k.insertion):i for i,k in enumerate(top.keys)}
        queries=np.asarray([(lookup[s['chain'],s['resnum'],s['icode']],GROUPS.index(s['group'])) for s in sites],np.int32)
        assert np.array_equal(raw['query_residue'],queries[:,0]) and np.array_equal(raw['query_group'],queries[:,1])
        assert np.array_equal(raw['nodes'][:,:20],np.eye(20,dtype=np.float32)[top.native_index])
        for name in ['w_burial','w_interface','interface','partner_distance_A','rsa_free']:
            assert np.array_equal(raw[name],np.asarray([s[name] for s in sites],bool if name=='interface' else np.float32))
        same=side[raw['neighbors']]==side[:,None]
        assert np.array_equal(raw['branch_edge_mask'][1],raw['edge_mask']&same)
        site_side=side[raw['site_residue']]
        same_site=site_side[raw['site_neighbors']]==site_side[:,None]
        assert np.array_equal(raw['branch_site_edge_mask'][1],raw['site_edge_mask']&same_site)
        for name,value in raw.items():
            if value.dtype.kind=='f':assert np.isfinite(value).all(),name
        assert len(sites)==len(raw['query_residue'])
        manifest=MROWS[row['id']]
        assert manifest['teacher_frame_sha256']==NEW.by_id[uid]['sha256']
        assert manifest['residue_side']==side.tolist()
        assert manifest['query_provenance']==[s['provenance'] for s in sites]
        assert manifest['query_functional_atoms_rebuilt']==[s['functional_atoms_rebuilt'] for s in sites]
        result.update(status='passed',observed_heavy_rmsd_A=rmsd,queries=len(sites),modelled_residues=len(new_res))
    except Exception as exc:result.update(error=repr(exc),traceback=traceback.format_exc()[-3000:])
    return result


def run():
    require_compute(threads=17)
    import pyarrow.parquet as pq
    from pkatrain import production_graphs as pg
    rows=[r for r in pq.read_table(ROOT/'pool-v7-repair-v2/membership.parquet').to_pylist() if r['source']=='sabdab']
    class_c_holds=read(ROOT/'class-C-release.json')['records']
    assert all(r['membership_hold_released'] for r in class_c_holds)
    graphs=pg.output(ROOT/'graphs','sabdab')/'store-v2';cpus=sorted(os.sched_getaffinity(0))[1:]
    with ProcessPoolExecutor(16,initializer=initialise,initargs=(ROOT/'build-packed',AUDIT/'sabdab/prepared',graphs,cpus)) as pool:
        results=list(pool.map(one,rows,chunksize=4))
    failures=[r for r in results if r['status']!='passed']
    atomic_json(ROOT/'semantic-verification.json',dict(status='passed' if not failures else 'failed',checked=len(results),failures=failures,
        queries=sum(r.get('queries',0) for r in results),modelled_residues=sum(r.get('modelled_residues',0) for r in results),
        original_class_C_membership_holds_released=len(class_c_holds),
        max_observed_heavy_rmsd_A=max((r.get('observed_heavy_rmsd_A',0) for r in results),default=0),
        checks=['native atom inventory/identity','exact published roles','only short-gap residues modelled','long defects and exclusions retained',
            'component context and untyped 30 A','disulfide Cys and ARG exclusions','whole-antibody side partition',
            'all teacher chemical atoms/coordinates regenerated from graph structure','all attached graph targets exact','all graph features finite'],release_active=False))
    if failures:raise ValueError('Full repair semantics failed: '+str(len(failures)))


if __name__=='__main__':run()
