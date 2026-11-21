"""Whole-Fv structures through the shared ANARCI partner-unit path, step 1."""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import pickle
from functools import partial
import itertools
import time
from concurrent.futures import ThreadPoolExecutor,as_completed
import urllib.request

import numpy as np

from pkabench.runtime import atomic_json,digest,require_compute
from masif_partner_units import antibody_domains,antibody_family,antibody_side,antibody_reference,single_heavy_domain

FORMAT='pinder-pkai-fv-structures-v1'
CAMELID={'alpaca','llama','camel','dromedary','camelid','vicugna'}


def initialize_candidates(candidates):
    global FV_CANDIDATES
    FV_CANDIDATES=candidates


def initialize_numbered(numbered):
    global FV_NUMBERED
    FV_NUMBERED=numbered


def audit(runtime,v5,output):
    """Freeze membership and candidate evidence before any RCSB download."""
    runtime=Path(runtime);v5=Path(v5);output=Path(output);build=output/'build'
    from pkabench.training_pools import pinder_chains
    paths=dict(pool=v5/'pool/pool-v5/pool-v5.json',train=v5/'pool/pool-v5/pinder.tsv',val=v5/'pool/pool-v5/pinder-val.tsv',
        anarci=v5/'pool/anarci.json',state=v5/'pool/state.pkl',sequences=v5/'pool/anarci-input.fasta')
    pins={k:dict(path=str(p),sha256=digest(p)) for k,p in paths.items()}
    manifest=json.loads(paths['pool'].read_text())
    for key,field in [('train','pool'),('val','validation')]:
        if pins[key]['sha256']!=manifest['datasets']['pinder'][field]['sha256']:raise ValueError('v5 membership changed')
    if pins['anarci']['sha256']!=manifest['abag_rule']['anarci_json_sha256']:raise ValueError('v5 ANARCI evidence changed')
    numbered=json.loads(paths['anarci'].read_text())['numbered'];chains,sequences=pinder_chains(runtime)
    # Trusted local pool-builder snapshot, never a downloaded pickle.
    with paths['state'].open('rb') as stream:state=pickle.load(stream)
    candidates={r['id']:r for r in state['candidates']['pinder'][0]}
    candidates.update({r['id']:r for r in state['validation']['pinder']})
    by_pdb=defaultdict(list);light_pdb=set();candidate_units={}
    for rid,row in sorted(candidates.items()):
        if rid not in chains:continue
        seq=[sequences[k] for k in chains[rid]];families=[antibody_family(s,numbered) for s in seq]
        if 'L' in families:light_pdb.add(row['pdb_id'])
        if not any(f in ('H','L') for f in families):continue
        entry=runtime/'pretraining/pinder-pkai-v1/entries'/rid
        if not (entry/'AB.cif.gz').is_file():continue
        by_pdb[row['pdb_id']].append(rid)
        candidate_units[rid]=dict(id=rid,pdb_id=row['pdb_id'],sequences=seq,families=families,
            domains=[antibody_domains(s,numbered) for s in seq])
    cases=[];unchanged=[]
    for split in ['train','val']:
        raw=paths[split].read_text().splitlines(keepends=True);rows=list(csv.DictReader(raw,delimiter='\t'))
        if len(rows)!=len(raw)-1:raise ValueError('membership contains multiline fields')
        for row,line in zip(rows,raw[1:]):
            evidence=dict(id=row['id'],split=split,group=row['group'],membership_row=line,row_sha256=hashlib.sha256(line.encode()).hexdigest())
            if row['stratum']!='Ab/Ag':unchanged.append(dict(evidence,kind='non-Ab/Ag'));continue
            rid=row['id'];seq=[sequences[k] for k in chains[rid]]
            try:side,_=antibody_side(seq,numbered)
            except ValueError as exc:
                cases.append(dict(evidence,pdb_id=row['pdb_id'],kind='unresolved',error=str(exc)));continue
            family=antibody_family(seq[side],numbered);domains=antibody_domains(seq[side],numbered)
            species={d.get('species','') for d in domains}
            if family=='scFv':kind='scFv'
            elif domains and all(d['chain_type']=='H' and d.get('species') in CAMELID for d in domains) and family=='ambiguous':kind='nanobody'
            elif family=='L':kind='Fab-light'
            elif family=='H' and row['pdb_id'] in light_pdb:kind='Fab-heavy'
            elif family=='H' and species&CAMELID:kind='nanobody'
            elif family=='H':kind='heavy-unresolved'
            else:kind='unresolved'
            case=dict(evidence,pdb_id=row['pdb_id'],kind=kind,ab_state='AB'[side],ag_state='AB'[1-side],
                ab_family=family,sequences=seq,domains=domains,candidate_ids=by_pdb.get(row['pdb_id'],[]))
            if kind in ('nanobody','scFv'):unchanged.append(case)
            else:cases.append(case)
    fab_pdbs=sorted({c['pdb_id'] for c in cases if c['kind']!='unresolved'})
    if len(fab_pdbs)>300:raise ValueError('Fab mmCIF allowlist exceeds the approved 300-file cap')
    atomic_json(build/'audit.json',dict(format=FORMAT,cases=cases,unchanged=unchanged,candidates=candidate_units,input_pins=pins,
        pdb_download_allowlist=fab_pdbs,max_downloads=300,counts=dict(Counter(c['split']+'/'+c['kind'] for c in cases+unchanged)),
        classification_limits=['ANARCI H-only non-camelid chains without observed light evidence remain unresolved until structure assembly',
            'Light evidence anywhere in a PDB proposes a Fab candidate; complementary ANARCI roles and variable-domain geometry must confirm it']))
    atomic_json(build/'audit-summary.json',dict(counts=dict(Counter(c['split']+'/'+c['kind'] for c in cases+unchanged)),
        candidate_records=len(cases),candidate_pdbs=len(fab_pdbs),prepared_partner_candidates=len(candidate_units),
        unchanged_records=len(unchanged),input_pins=pins))


def load_audit(output):return json.loads((Path(output)/'build/audit.json').read_text())


def write_gzip_json(path,value):
    with Path(path).open('wb') as stream:
        with gzip.GzipFile(fileobj=stream,mode='wb',mtime=0) as gz:gz.write(json.dumps(value,separators=(',',':'),allow_nan=False).encode())


def read_gzip_json(path):
    with gzip.open(path,'rt') as stream:return json.load(stream)


def entry_hashes(entry):return {name:digest(Path(entry)/name) for name in ['AB.cif.gz','map_A.json','map_B.json']}


def assemble_pinder_one(task):
    runtime,case=task;runtime=Path(runtime);candidates=FV_CANDIDATES
    from masif_fv_geometry import partner,antigen_frame,fv_geometry,variable_ca
    row=dict(id=case['id'],split=case['split'],kind=case['kind'],status='needs_rcsb',attempts=[])
    if case['kind']=='unresolved':return dict(row,status='dropped',reason='multiple_or_unresolved_variable_domains')
    entry=runtime/'pretraining/pinder-pkai-v1/entries'/case['id']
    try:
        own=partner(str(entry),case['ab_state']);ag=partner(str(entry),case['ag_state']);side='AB'.index(case['ab_state'])
        own_ref=case['sequences'][side];wanted='L' if case['ab_family']=='H' else 'H';valid=[]
        own_chain=case['id'].split('--')[side].split('__')[1].rsplit('_',1)[0]
        for cid in case['candidate_ids']:
            if cid==case['id']:continue
            candidate=candidates[cid]
            for other_side,family in enumerate(candidate['families']):
                if family!=wanted or candidate['families'][1-other_side] is not None:continue
                other_entry=runtime/'pretraining/pinder-pkai-v1/entries'/cid
                try:
                    other=partner(str(other_entry),'AB'[other_side]);other_ag=partner(str(other_entry),'AB'[1-other_side])
                    frame=antigen_frame(ag,other_ag)
                    geometry=fv_geometry(own,other,own_ref,case['domains'],candidate['sequences'][other_side],candidate['domains'][other_side],case['ab_family'],frame['rmsd_A'])
                    a=variable_ca(own,own_ref,case['domains'],case['ab_family']);b=variable_ca(other,candidate['sequences'][other_side],candidate['domains'][other_side],wanted)
                    contact_pairs=int((np.linalg.norm(a[:,None]-b[None,:],axis=-1)<8).sum())
                    chain=cid.split('--')[other_side].split('__')[1].rsplit('_',1)[0]
                    hl_evidence=any(set([own_chain,chain])=={part.split('__')[1].rsplit('_',1)[0] for part in rid.split('--')}
                        for rid in case['candidate_ids'] if set(candidates[rid]['families'])=={'H','L'})
                    components=dict(H=own if case['ab_family']=='H' else other,L=own if case['ab_family']=='L' else other,Ag=ag)
                    valid.append(dict(components=components,partner_entry=cid,partner_state='AB'[other_side],
                        source_kind='pinder-partner-antigen',geometry=geometry,antigen_frame=frame,
                        variable_contact_pairs=contact_pairs,cognate_HL_entry=hl_evidence,
                        source_hashes={case['id']:entry_hashes(entry),cid:entry_hashes(other_entry)},
                        domains=dict(own=case['domains'],complement=candidate['domains'][other_side]),
                        references={case['ab_family']:dict(sequence=own_ref,domains=case['domains']),wanted:dict(sequence=candidate['sequences'][other_side],domains=candidate['domains'][other_side])}))
                except Exception as exc:row['attempts'].append(dict(candidate=cid,reason=str(exc)))
        if valid:
            valid.sort(key=lambda x:(-int(x['cognate_HL_entry']),-x['variable_contact_pairs'],-x['antigen_frame']['anchors'],x['partner_entry']))
            result=valid[0];row.update(status='assembled',assembly=result,valid_candidates=len(valid))
        else:row['reason']='no_valid_complementary_PINDER_partner_with_identical_antigen_frame'
    except Exception as exc:row.update(status='dropped',reason='invalid_original_partner_input: '+str(exc))
    return row


def assemble_pinder(runtime,output,workers):
    output=Path(output);audit_data=load_audit(output);candidates=audit_data['candidates'];results=[]
    with ProcessPoolExecutor(workers,initializer=initialize_candidates,initargs=(candidates,)) as pool:
        for row in pool.map(assemble_pinder_one,[(str(runtime),c) for c in audit_data['cases']]):results.append(row)
    write_gzip_json(output/'build/pinder-results.json.gz',results)
    needed=sorted({next(c['pdb_id'] for c in audit_data['cases'] if c['id']==r['id']) for r in results if r['status']=='needs_rcsb'})
    if not set(needed)<=set(audit_data['pdb_download_allowlist']) or len(needed)>300:raise ValueError('RCSB request exceeds approved Fab PDB allowlist/cap')
    atomic_json(output/'build/download-plan.json',dict(pdb_ids=needed,max_unique_files=300,max_HTTP_requests=300,
        source_audit_sha256=digest(output/'build/audit.json')))
    atomic_json(output/'build/pinder-summary.json',dict(counts=dict(Counter(r['status'] for r in results)),RCSB_PDBs=len(needed)))


def fetch_rcsb(output,workers):
    output=Path(output);plan=json.loads((output/'build/download-plan.json').read_text());folder=output/'rcsb'
    folder.mkdir(exist_ok=False)  # User-approved downloads enter a NEW EMPTY folder.
    ids=plan['pdb_ids'];allowed=set(load_audit(output)['pdb_download_allowlist'])
    if not set(ids)<=allowed or len(ids)>300:raise ValueError('unapproved RCSB download')
    def fetch(pdb):
        if len(pdb)!=4 or not pdb.isalnum():raise ValueError('unsafe PDB identifier')
        url='https://files.rcsb.org/download/'+pdb.upper()+'.cif.gz';path=folder/(pdb+'.cif.gz');pending=path.with_suffix('.pending')
        row=dict(pdb_id=pdb,url=url,status='failed',HTTP_requests=1)
        try:
            request=urllib.request.Request(url,headers={'User-Agent':'jax-Ka-Fv-structure-preparation/1.0'})
            with urllib.request.urlopen(request,timeout=120) as response,pending.open('wb') as stream:
                while True:
                    chunk=response.read(1024**2)
                    if not chunk:break
                    stream.write(chunk)
            pending.replace(path)
            from masif_fv_geometry import read_chains
            chains=read_chains(str(path))
            if not chains:raise ValueError('RCSB file has no amino-acid chains in its first model')
            row.update(status='complete',sha256=digest(path),bytes=path.stat().st_size,protein_chains=len(chains))
        except Exception as exc:row['error']=type(exc).__name__+': '+str(exc)
        finally:pending.unlink(missing_ok=True)
        return row
    results=[]
    with ThreadPoolExecutor(workers) as pool:
        for future in as_completed([pool.submit(fetch,pdb) for pdb in ids]):
            results.append(future.result());atomic_json(output/'build/download-progress.json',dict(done=len(results),total=len(ids),counts=dict(Counter(r['status'] for r in results))))
    atomic_json(output/'build/downloads.json',dict(records=sorted(results,key=lambda r:r['pdb_id']),HTTP_requests=len(ids),max_unique_files=300))
    from masif_fv_geometry import sequence,read_chains,declared_sequences
    numbered=json.loads(Path(load_audit(output)['input_pins']['anarci']['path']).read_text())['numbered'];sequences={};index={}
    for row in results:
        if row['status']!='complete':continue
        chains=read_chains(str(folder/(row['pdb_id']+'.cif.gz')));chain_info={};declared=declared_sequences(str(folder/(row['pdb_id']+'.cif.gz')))
        for seq in declared['sequences'].values():
            key='s'+hashlib.sha256(seq.encode()).hexdigest()[:20]
            if key not in numbered:sequences[key]=seq
        for name,residues in chains.items():
            seq=sequence(residues);key='s'+hashlib.sha256(seq.encode()).hexdigest()[:20];chain_info[name]=dict(sequence_key=key,n=len(seq))
            if key not in numbered:sequences[key]=seq
        index[row['pdb_id']]=dict(observed_chains=chain_info,declared=declared)
    (output/'build/rcsb-sequences.fasta').write_text(''.join('>'+k+'\n'+seq+'\n' for k,seq in sorted(sequences.items())))
    atomic_json(output/'build/rcsb-chain-index.json',dict(chains=index,new_sequences=len(sequences),fasta_sha256=digest(output/'build/rcsb-sequences.fasta')))


def number_rcsb(output,workers):
    from masif_pkpdb_abag import number_chunk,read_fasta
    output=Path(output);path=output/'build/rcsb-sequences.fasta';items=sorted(read_fasta(path).items());numbered={}
    tasks=[items[i:i+32] for i in range(0,len(items),32)]
    with ProcessPoolExecutor(workers) as pool:
        for values in pool.map(partial(number_chunk,details=True),tasks):numbered.update(values)
    import importlib.metadata
    atomic_json(output/'build/rcsb-numbered.json',dict(numbered=numbered,sequence_fasta_sha256=digest(path),scheme='imgt',
        anarci_version=importlib.metadata.version('anarci'),source='ANARCI role evidence via shared masif_pkpdb_abag.number_chunk'))


def assemble_rcsb_one(task):
    runtime,output,case=task;output=Path(output);runtime=Path(runtime);numbered=FV_NUMBERED
    from masif_fv_geometry import read_chains,partner,sequence,matched,ca,kabsch,transform,fv_geometry,variable_ca,declared_sequences
    entry=runtime/'pretraining/pinder-pkai-v1/entries'/case['id'];path=output/'rcsb'/(case['pdb_id']+'.cif.gz')
    row=dict(id=case['id'],split=case['split'],kind=case['kind'],status='dropped',attempts=[])
    if not path.exists():return dict(row,reason='RCSB_download_unavailable')
    try:
        own=partner(str(entry),case['ab_state']);ag=partner(str(entry),case['ag_state']);own_ref=case['sequences']['AB'.index(case['ab_state'])]
        chains=read_chains(str(path));own_candidates=[];ag_candidates=[];declared=declared_sequences(str(path));role_refs={}
        for name,residues in chains.items():
            references=[declared['sequences'][e] for e in declared['chain_entities'].get(name,[])]
            role_refs[name]=antibody_reference(sequence(residues),references,numbered)
        for name,residues in chains.items():
            for query,result in [(own,own_candidates),(ag,ag_candidates)]:
                try:pairs=matched(query,residues);result.append((name,pairs))
                except ValueError:pass
        fits=[]
        for (own_name,own_pairs),(ag_name,ag_pairs) in itertools.product(own_candidates,ag_candidates):
            if own_name==ag_name:continue
            p=np.vstack([ca(chains[own_name])[[j for i,j in own_pairs]],ca(chains[ag_name])[[j for i,j in ag_pairs]]])
            q=np.vstack([ca(own)[[i for i,j in own_pairs]],ca(ag)[[i for i,j in ag_pairs]]]);good=np.isfinite(p).all(1)&np.isfinite(q).all(1)
            if good.sum()<10:continue
            rotation,translation,rmsd=kabsch(p[good],q[good]);fits.append((rmsd,own_name,ag_name,rotation,translation,int(good.sum())))
        if not fits:return dict(row,reason='RCSB_no_sequence_matched_own_plus_antigen_superposition')
        fits.sort(key=lambda x:(x[0],x[1],x[2]));best=None;best_score=None;wanted='L' if case['ab_family']=='H' else 'H'
        for rmsd,own_name,ag_name,rotation,translation,anchors in fits:
            if rmsd>2.:
                row['attempts'].append(dict(own_chain=own_name,antigen_chain=ag_name,reason='superposition_RMSD_above_2A',rmsd_A=rmsd));continue
            for name,residues in chains.items():
                reference,domains,family=role_refs[name]
                if name in (own_name,ag_name) or family!=wanted:continue
                try:
                    other=transform(residues,rotation,translation)
                    geometry=fv_geometry(own,other,own_ref,case['domains'],reference,domains,case['ab_family'],rmsd)
                    a=variable_ca(own,own_ref,case['domains'],case['ab_family']);b=variable_ca(other,reference,domains,wanted)
                    contacts=int((np.linalg.norm(a[:,None]-b[None,:],axis=-1)<8).sum());score=(round(rmsd,6),-contacts,own_name,ag_name,name)
                    if best_score is None or score<best_score:
                        best_score=score;best=dict(components=dict(H=own if case['ab_family']=='H' else other,L=own if case['ab_family']=='L' else other,Ag=ag),
                            source_kind='rcsb-sequence-kabsch',partner_entry='rcsb:'+case['pdb_id']+':'+name,
                            RCSB_own_chain=own_name,RCSB_antigen_chain=ag_name,RCSB_partner_chain=name,geometry=geometry,
                            transform=dict(rotation=rotation.tolist(),translation=translation.tolist(),anchors=anchors),variable_contact_pairs=contacts,
                            source_hashes={case['id']:entry_hashes(entry),'RCSB':digest(path)},domains=dict(own=case['domains'],complement=domains),
                            references={case['ab_family']:dict(sequence=own_ref,domains=case['domains']),wanted:dict(sequence=reference,domains=domains)})
                except Exception as exc:row['attempts'].append(dict(own_chain=own_name,antigen_chain=ag_name,partner_chain=name,reason=str(exc)))
        if best is None:
            # A humanised/single-domain H need not be camelid by ANARCI species.
            # Preserve it only with a good source fit and NO deposited light
            # domain, including entity sequences with unresolved coordinates.
            sequences_to_check=list(declared['sequences'].values())+[sequence(r) for r in chains.values()]
            has_light=any(any(d['chain_type'] in ('K','L') for d in numbered.get('s'+hashlib.sha256(s.encode()).hexdigest()[:20],[])) for s in sequences_to_check)
            if case['kind']=='heavy-unresolved' and single_heavy_domain(own_ref,case['domains']) and not has_light and fits[0][0]<=2.:
                return dict(row,status='unchanged',resolved_kind='single-domain-H',reason='single_numbered_H_construct_and_no_deposited_light_domain',
                    resolution=dict(rcsb_sha256=digest(path),best_source_fit_RMSD_A=fits[0][0],declared_polypeptide_entities=len(declared['sequences'])))
            return dict(row,reason='RCSB_no_complementary_numbered_partner_passing_RMSD_and_VH_VL_geometry')
        row.update(status='assembled',assembly=best);return row
    except Exception as exc:return dict(row,reason=type(exc).__name__+': '+str(exc))


def assemble_rcsb(runtime,output,workers):
    output=Path(output);audit_data=load_audit(output);rows=read_gzip_json(output/'build/pinder-results.json.gz');needed={r['id'] for r in rows if r['status']=='needs_rcsb'}
    numbered=json.loads(Path(audit_data['input_pins']['anarci']['path']).read_text())['numbered'];numbered.update(json.loads((output/'build/rcsb-numbered.json').read_text())['numbered'])
    results=[]
    with ProcessPoolExecutor(workers,initializer=initialize_numbered,initargs=(numbered,)) as pool:
        for row in pool.map(assemble_rcsb_one,[(str(runtime),str(output),c) for c in audit_data['cases'] if c['id'] in needed]):
            results.append(row);atomic_json(output/'build/assembly-progress.json',dict(done=len(results),total=len(needed),counts=dict(Counter(r['status'] for r in results))))
    write_gzip_json(output/'build/rcsb-results.json.gz',results)


def finalize(runtime,output):
    from masif_fv_geometry import equivalent,write_structure,partner,matched
    output=Path(output)
    if (output/'manifest.json').exists():raise FileExistsError('completed structure build is immutable')
    audit_data=load_audit(output);cases={c['id']:c for c in audit_data['cases']};rows={r['id']:r for r in read_gzip_json(output/'build/pinder-results.json.gz')}
    for r in read_gzip_json(output/'build/rcsb-results.json.gz'):rows[r['id']]=r
    if set(rows)!=set(cases):raise ValueError('step-1 outcome inventory incomplete')
    groups=defaultdict(list);drops=[];resolved_unchanged=[]
    for rid,row in sorted(rows.items()):
        if row['status']=='unchanged':
            resolved_unchanged.append(dict(cases[rid],kind=row['resolved_kind'],resolution=row['resolution']));continue
        if row['status']!='assembled':
            drop={k:v for k,v in row.items() if k!='assembly'};drop.update(pdb_id=cases[rid]['pdb_id'],domain_evidence=cases[rid].get('domains'))
            attempts=row.get('attempts',[])
            if attempts and all(a.get('reason')=='superposition_RMSD_above_2A' for a in attempts):
                drop.update(reason='superposition_RMSD_above_2A',best_fit_RMSD_A=min(a['rmsd_A'] for a in attempts))
            drops.append(drop);continue
        group=groups[cases[rid]['pdb_id']];match=next((g for g in group if all(equivalent(member['assembly']['components'],row['assembly']['components']) for member in g)),None)
        if match is None:group.append([row])
        else:match.append(row)
    entries=[]
    for pdb,clusters in sorted(groups.items()):
        for cluster in clusters:
            cluster.sort(key=lambda r:(r['assembly']['source_kind']!='pinder-partner-antigen',-sum(len(x) for x in r['assembly']['components'].values()),r['id']))
            chosen=cluster[0];aliases=sorted(r['id'] for r in cluster);key=hashlib.sha256(json.dumps(aliases).encode()).hexdigest()[:16];rid=pdb+'__fv__'+key
            entry=output/'entries'/rid;entry.mkdir(exist_ok=True);mapping=write_structure(chosen['assembly']['components'],entry/'AB.cif.gz')
            assembly={k:v for k,v in chosen['assembly'].items() if k!='components'}
            record=dict(format=FORMAT,id=rid,pdb_id=pdb,status='structures_only_labels_pending',source_record_ids=aliases,chosen_source_record=chosen['id'],chosen_own_family=cases[chosen['id']]['ab_family'],
                source_membership=[{k:cases[a][k] for k in ['id','split','group','row_sha256']} for a in aliases],
                splits=sorted({cases[a]['split'] for a in aliases}),source_kind=assembly['source_kind'],assembly=assembly,
                cif_sha256=digest(entry/'AB.cif.gz'),**mapping)
            record['split_conflict']=len(record['splits'])>1
            record['alias_residue_maps']={}
            for alias in aliases:
                case=cases[alias];original=Path(runtime)/'pretraining/pinder-pkai-v1/entries'/alias;parts={};unmapped=[]
                for state,role in [(case['ab_state'],case['ab_family']),(case['ag_state'],'Ag')]:
                    residues=partner(str(original),state);target=chosen['assembly']['components'][role];pairs=matched(residues,target)
                    label='G' if role=='Ag' else role
                    parts[role]=[dict(original=r['key'],output=[label,j+1,'']) for i,j in pairs for r in [residues[i]]]
                    mapped={i for i,j in pairs};unmapped.extend(dict(role=role,original=r['key']) for i,r in enumerate(residues) if i not in mapped)
                record['alias_residue_maps'][alias]=dict(parts=parts,unmapped=unmapped,source_hashes=entry_hashes(original))
            atomic_json(entry/'structure.json',record);entry_row={k:record[k] for k in ['id','pdb_id','source_record_ids','splits','split_conflict','source_kind','cif_sha256','observed_residues']}
            entry_row['structure_sha256']=digest(entry/'structure.json');entries.append(entry_row)
    unchanged=[]
    for row in audit_data['unchanged']+resolved_unchanged:
        entry=Path(runtime)/'pretraining/pinder-pkai-v1/entries'/row['id']
        unchanged.append(dict(row,source_entry=str(entry),source_mode='unchanged_reference_no_copy'))
    for value in audit_data['input_pins'].values():
        if digest(value['path'])!=value['sha256']:raise ValueError('original v5 input changed during structure build')
    downloads=json.loads((output/'build/downloads.json').read_text())
    if len(list((output/'rcsb').glob('*.cif.gz')))>300 or downloads['HTTP_requests']>300:raise ValueError('approved RCSB cap exceeded')
    atomic_json(output/'drops.json',dict(records=drops,counts=dict(Counter(r['reason'] for r in drops))))
    atomic_json(output/'passthrough.json',dict(records=unchanged,policy='original membership row bytes and source entries unchanged'))
    atomic_json(output/'manifest.json',dict(format=FORMAT,stage=1,status='structure_build_complete',entries=entries,
        source_inputs=audit_data['input_pins'],original_inputs_unchanged=True,
        counts=dict(assembled_source_records=sum(len(e['source_record_ids']) for e in entries),unique_Fv_entries=len(entries),
            merged_duplicates=sum(len(e['source_record_ids'])-1 for e in entries),dropped_records=len(drops),unchanged_records=len(unchanged),
            PINDER_source_entries=sum(e['source_kind']=='pinder-partner-antigen' for e in entries),RCSB_source_entries=sum(e['source_kind']=='rcsb-sequence-kabsch' for e in entries),
            cross_split_structural_units=sum(e['split_conflict'] for e in entries)),
        scope='structures only; no teacher labels, branch masks, pool-v6, training or PeSTo',
        geometry_gates=dict(max_superposition_RMSD_A=2.,VH_VL_min_CA_A=[3.,8.]),
        RCSB=dict(unique_files=sum(r['status']=='complete' for r in downloads['records']),HTTP_requests=downloads['HTTP_requests'],cap=300),
        side_policy='H and L side 0 antibody; G side 1 antigen; full observed chains retained; variable-domain CA geometry uses ANARCI boundaries'))


def verify(runtime,output):
    """Independent readback of structures, source transforms and v5 identity."""
    from masif_fv_geometry import read_chains,partner,matched,ca,transform,fv_geometry,antigen_frame
    from masif_partner_units import inventory_v5
    output=Path(output);runtime=Path(runtime);manifest=json.loads((output/'manifest.json').read_text());audit_data=load_audit(output)
    cases={c['id']:c for c in audit_data['cases']};results=[];coordinates_max=0.;hashes={}
    def checked_hash(path,expected):
        path=str(path)
        if path not in hashes:hashes[path]=digest(path)
        if hashes[path]!=expected:raise ValueError('original input changed: '+path)
    for unit in manifest['entries']:
        entry=output/'entries'/unit['id'];checked_hash(entry/'structure.json',unit['structure_sha256']);data=json.loads((entry/'structure.json').read_text());assembly=data['assembly'];case=cases[data['chosen_source_record']]
        checked_hash(entry/'AB.cif.gz',data['cif_sha256']);chains=read_chains(str(entry/'AB.cif.gz'))
        if list(chains)!=['H','L','G']:raise ValueError('output does not contain H, L and antigen chains')
        own_entry=runtime/'pretraining/pinder-pkai-v1/entries'/case['id'];own=partner(str(own_entry),case['ab_state']);ag=partner(str(own_entry),case['ag_state'])
        for rid,pins in assembly['source_hashes'].items():
            if rid=='RCSB':checked_hash(output/'rcsb'/(case['pdb_id']+'.cif.gz'),pins)
            else:
                for name,sha in pins.items():checked_hash(runtime/'pretraining/pinder-pkai-v1/entries'/rid/name,sha)
        if assembly['source_kind']=='pinder-partner-antigen':
            other_entry=runtime/'pretraining/pinder-pkai-v1/entries'/assembly['partner_entry'];other=partner(str(other_entry),assembly['partner_state'])
            rmsd=antigen_frame(ag,partner(str(other_entry),'B' if assembly['partner_state']=='A' else 'A'))['rmsd_A']
        else:
            source=read_chains(str(output/'rcsb'/(case['pdb_id']+'.cif.gz')));rotation=np.asarray(assembly['transform']['rotation']);translation=np.asarray(assembly['transform']['translation'])
            if not np.allclose(rotation.T@rotation,np.eye(3),atol=1e-8) or not np.isclose(np.linalg.det(rotation),1.,atol=1e-8):raise ValueError('improper stored rigid transformation')
            other=transform(source[assembly['RCSB_partner_chain']],rotation,translation);p=[];q=[]
            for query,name in [(own,assembly['RCSB_own_chain']),(ag,assembly['RCSB_antigen_chain'])]:
                pairs=matched(query,source[name]);p.extend(ca(source[name])[[j for i,j in pairs]]);q.extend(ca(query)[[i for i,j in pairs]])
            p=np.asarray(p);q=np.asarray(q);good=np.isfinite(p).all(1)&np.isfinite(q).all(1)
            rmsd=float(np.sqrt(np.mean(np.sum((p[good]@rotation.T+translation-q[good])**2,axis=1))))
        if not np.isclose(rmsd,assembly['geometry']['superposition_rmsd_A'],atol=1e-7):raise ValueError('source superposition RMSD changed on replay')
        expected=dict(H=own if case['ab_family']=='H' else other,L=own if case['ab_family']=='L' else other,G=ag)
        for label,residues in expected.items():
            if len(chains[label])!=len(residues):raise ValueError('residue count changed while writing mmCIF')
            for before,after in zip(residues,chains[label]):
                if before['name']!=after['name']:raise ValueError('residue chemistry changed while writing mmCIF')
                b={name:(element,np.asarray(xyz)) for name,element,xyz in before['atoms']};a={name:(element,np.asarray(xyz)) for name,element,xyz in after['atoms']}
                if set(a)!=set(b):raise ValueError('heavy atoms lost or introduced while writing mmCIF')
                for name in a:
                    if a[name][0]!=b[name][0]:raise ValueError('atom element changed')
                    error=float(np.linalg.norm(a[name][1]-b[name][1]));coordinates_max=max(coordinates_max,error)
                    if error>.002:raise ValueError('written atom differs from source/transformed coordinates')
        refs=assembly['references'];geometry=fv_geometry(chains['H'],chains['L'],refs['H']['sequence'],refs['H']['domains'],refs['L']['sequence'],refs['L']['domains'],'H',rmsd)
        if abs(geometry['VH_VL_min_CA_A']-assembly['geometry']['VH_VL_min_CA_A'])>.003:raise ValueError('written VH-VL geometry differs')
        if data['side_by_residue']!=[0]*(len(chains['H'])+len(chains['L']))+[1]*len(chains['G']):raise ValueError('side assignments split H/L')
        keys_a={tuple(r[2:]) for r in data['maps']['A']};keys_b={tuple(r[2:]) for r in data['maps']['B']}
        if keys_a&keys_b or keys_a|keys_b!={tuple(r[2:]) for r in data['maps']['AB']}:raise ValueError('side maps do not partition full structure')
        results.append(dict(id=unit['id'],status='passed',geometry=geometry,source_records=len(unit['source_record_ids'])))
    drops=json.loads((output/'drops.json').read_text())['records'];unchanged=json.loads((output/'passthrough.json').read_text())['records']
    seen=[rid for e in manifest['entries'] for rid in e['source_record_ids']]+[r['id'] for r in drops]+[r['id'] for r in unchanged]
    if len(set(seen))!=len(seen) or set(seen)!={r['id'] for r in audit_data['cases']+audit_data['unchanged']}:raise ValueError('source records missing or multiply assigned')
    for r in unchanged:
        if hashlib.sha256(r['membership_row'].encode()).hexdigest()!=r['row_sha256']:raise ValueError('passthrough membership row changed')
    for pin in audit_data['input_pins'].values():checked_hash(pin['path'],pin['sha256'])
    v5=Path(audit_data['input_pins']['pool']['path']).parents[2];_,old_inventory=inventory_v5(v5,runtime)
    baseline=runtime.parent/'anm-pilot-v1/masif-pinder-abag-v1/release/quality.json'
    same_inventory=None
    if baseline.exists():
        expected_inventory=json.loads(baseline.read_text())['source_inventory_sha256'];same_inventory=old_inventory['inventory_sha256']==expected_inventory
        if not same_inventory:raise ValueError('shared role refactor changed the original v5 partner inventory')
    atomic_json(output/'verification.json',dict(status='passed',entries=len(results),source_records=len(seen),results=results,
        max_written_atom_displacement_A=coordinates_max,original_inputs_unchanged=True,original_v5_partner_inventory_identical=same_inventory,
        no_teacher_labels=True,no_training_store=True,no_pool_v6=True,manifest_sha256=digest(output/'manifest.json')))


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('command',choices=['audit','pinder','fetch','number','rcsb','finalize','verify']);p.add_argument('--runtime',type=Path,required=True)
    p.add_argument('--v5',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--workers',type=int,default=8);a=p.parse_args()
    require_compute(threads=int(os.environ['SLURM_CPUS_PER_TASK']),allow_comp1400=True)
    if a.command=='audit':audit(a.runtime,a.v5,a.output)
    elif a.command=='pinder':assemble_pinder(a.runtime,a.output,a.workers)
    elif a.command=='fetch':fetch_rcsb(a.output,a.workers)
    elif a.command=='number':number_rcsb(a.output,a.workers)
    elif a.command=='rcsb':assemble_rcsb(a.runtime,a.output,a.workers)
    elif a.command=='finalize':finalize(a.runtime,a.output)
    else:verify(a.runtime,a.output)


if __name__=='__main__':main()
