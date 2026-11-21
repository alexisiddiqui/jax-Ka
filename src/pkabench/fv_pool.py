"""Pool-v6: immutable whole-Fv replacement, side tables and packed PINDER data.

All outputs live in a fresh release directory. Original v1/v5 sources are
read-only; legacy records and table rows are reused exactly. No GPU inference
or training is performed here.
"""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import copy
import csv
import gzip
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import pickle
import shutil
import subprocess
import sys
import tarfile
import time
import zipfile

import numpy as np
from .runtime import atomic_json,digest,require_compute

RUNTIME=Path('/home/coulson/oc/lina4225/_runtime/jax-Ka/pkabench')
V5=Path('/home/coulson/oc/lina4225/_runtime/abdata-v5')
FV=RUNTIME/'pretraining/pinder-pkai-fv-v1'
LABELS=FV/'labels-v3'
REPO=Path(__file__).resolve().parents[2]
FV_REL='pretraining/pinder-pkai-fv-v1/labels-v3'
TABLES=('backbone-v1','sidechains-v1','contacts-v1','residue-rsa-v1')
V6=V5.parent/'abdata-v6'
V6B=V5.parent/'abdata-v6b'


def comparison_releases(out):
    version=read(Path(out)/'registration.json')['version']
    return [('v6',V6)] if version=='pool-v6b' else [('v6b',V6B)] if version=='pool-v6c' else []


def pool_manifest(out):
    return Path(out)/'pool'/(read(Path(out)/'registration.json')['version']+'.json')


def ready_curated(out):
    path=Path(out)/'work/curation-ready-capacity.json'
    return read(path if path.exists() else Path(out)/'work/curation-ready.json')


def register_v6b(out,workers):
    require_compute(threads=workers);out=Path(out)
    if (out/'registration.json').exists():raise FileExistsError(out)
    for name in ['work','pool','logs','fv-build','fv-new','runtime','transfer','inputs']:(out/name).mkdir(parents=True,exist_ok=True)
    for name in ['numbered.json','screen-sequences.json']:shutil.copy2(V6/'work'/name,out/'work'/name)
    for kind in ['H','L']:
        folder=out/'work'/('heldout-'+kind);folder.mkdir()
        for name in ['q.fasta','t.fasta','hits.tsv']:shutil.copy2(V6/'work'/('heldout-'+kind)/name,folder/name)
    (out/'inputs/base-pinder').symlink_to(V6/'inputs/base-pinder',target_is_directory=True)
    previous=read(V6/'registration.json')
    pins=dict(previous['input_pins'])
    for p in [V6/'registration.json',V6/'work/screen.json',V6/'work/curation-ready.json',V6/'release.json',
              RUNTIME/'universe/combined-split-v1/index.json',out/'work/numbered.json']:
        pins[str(p)]=digest(p)
    inventory={str(p.relative_to(V6)):[p.stat().st_size,p.stat().st_mtime_ns] for p in V6.rglob('*') if p.is_file()}
    atomic_json(out/'work/v6-readonly-inventory.json',inventory)
    atomic_json(out/'registration.json',dict(previous,version='pool-v6b',input_pins=pins,
        code_pins={str(Path(__file__)):digest(Path(__file__))},base_release=str(V6),
        policy='H leak OR verified paired H+L hit OR exact full H/L sequence; light-only similarity permitted',
        unchanged_quality_exclusions=True,no_teacher_rerun=True,no_gpu=True))
    shutil.copy2(Path(__file__),out/'work/screen-code.py')
    print(json.dumps(dict(version='pool-v6b',entries=len(previous['entries']),v6_files_pinned=len(inventory))),flush=True)


def register_v6c(out,workers):
    require_compute(threads=workers);out=Path(out)
    if (out/'registration.json').exists():raise FileExistsError(out)
    for name in ['work','pool','logs','fv-build','runtime','transfer','inputs']:(out/name).mkdir(parents=True,exist_ok=True)
    previous=read(V6B/'registration.json');pins=dict(previous['input_pins'])
    for name in ['screen.json','screen-code.py','reference-pairs.json','numbered.json','screen-sequences.json']:
        shutil.copy2(V6B/'work'/name,out/'work'/name);pins[str(V6B/'work'/name)]=digest(V6B/'work'/name)
    for version,source in [('v6',V6),('v6b',V6B)]:
        inventory={str(p.relative_to(source)):[p.stat().st_size,p.stat().st_mtime_ns] for p in source.rglob('*') if p.is_file()}
        atomic_json(out/'work'/(version+'-readonly-inventory.json'),inventory)
    (out/'inputs/base-pinder').symlink_to(V6/'inputs/base-pinder',target_is_directory=True)
    for name in ['registration.json','release.json','work/curation-ready-capacity.json','work/no-supervision-causes.json']:
        pins[str(V6B/name)]=digest(V6B/name)
    atomic_json(out/'registration.json',dict(previous,version='pool-v6c',base_release=str(V6B),input_pins=pins,
        code_pins={str(Path(__file__)):digest(Path(__file__))},unchanged_quality_exclusions=False,
        evidence_selection='author chain intersect entity_poly.type == polypeptide(L), via atom_site label_entity_id/label_asym_id',
        structures_labels_readonly=True,no_teacher_rerun=True,no_gpu=True))
    print(json.dumps(dict(version='pool-v6c',leak_screen_sha256=digest(out/'work/screen.json'),entries=len(previous['entries']))),flush=True)


def protein_label_chains(cif,author_chains):
    """Project author IDs through protein entities; leave component atoms intact."""
    poly=cif.block['entity_poly'];entities={str(e) for e,t in zip(poly['entity_id'].as_array(str),poly['type'].as_array(str))
        if str(t).strip().lower()=='polypeptide(l)'}
    atom=cif.block['atom_site'];authors=set(author_chains)
    return sorted({str(label) for label,entity,author in zip(atom['label_asym_id'].as_array(str),
        atom['label_entity_id'].as_array(str),atom['auth_asym_id'].as_array(str)) if str(author) in authors and str(entity) in entities})


def audit_selection_case(row):
    """Read-only audit of the actual step-1/2 source selections."""
    from biotite.structure.io import pdbx
    import gemmi
    import re
    meta=read(FV/'entries'/row['id']/'structure.json')
    if meta['source_kind']!='rcsb-sequence-kabsch':return dict(id=row['id'],source_kind=meta['source_kind'],affected=False)
    path=FV/'rcsb'/(meta['pdb_id']+'.cif.gz')
    with gzip.open(path,'rt') as f:cif=pdbx.CIFFile.read(f)
    cat=cif.block['atom_site'];assembly=meta['assembly'];donor=assembly['RCSB_partner_chain']
    selected={assembly[k] for k in ['RCSB_own_chain','RCSB_partner_chain','RCSB_antigen_chain']}
    labels=cat['label_asym_id'].as_array(str);authors=cat['auth_asym_id'].as_array(str);entities=cat['label_entity_id'].as_array(str)
    poly=cif.block['entity_poly'];types=dict(zip(poly['entity_id'].as_array(str),poly['type'].as_array(str)))
    protein={str(e) for e,t in types.items() if str(t).lower()=='polypeptide(l)'}
    old_donor=sorted(set(labels[authors==donor]));new_donor=protein_label_chains(cif,[donor])
    old_selected=sorted(set(labels[np.isin(authors,list(selected))]));new_selected=protein_label_chains(cif,selected)
    # Structures read only amino-acid residues, unlike the broken evidence
    # projection. Check for actual non-protein amino acids, not water/SO4.
    names=cat['label_comp_id'].as_array(str);nums=cat['auth_seq_id'].as_array(str)
    model=cat['pdbx_PDB_model_num'].as_array(str) if 'pdbx_PDB_model_num' in cat else np.full(len(names),'1')
    nonprotein_aa=sorted({(str(a),str(n),str(c),str(e)) for a,n,c,e,m in zip(authors,nums,names,entities,model)
        if a in selected and e not in protein and m=='1' and gemmi.find_tabulated_residue(str(c)).is_amino_acid()})
    donor_entities=set(entities[authors==donor]);old_refs=set();new_refs=set()
    for e,sequence in zip(poly['entity_id'].as_array(str),poly['pdbx_seq_one_letter_code_can'].as_array(str)):
        if str(e) not in donor_entities:continue
        seq=''.join(re.sub(r'\([^)]*\)','X',str(sequence)).split()).upper();old_refs.add(seq)
        if str(e) in protein:new_refs.add(seq)
    structure_changed=False;anchor_audit=None
    if nonprotein_aa:
        from masif_fv_geometry import read_chains,partner,matched,ca,kabsch
        source=read_chains(str(path));cases=read(FV/'build/audit.json')['cases']
        case=next(c for c in cases if c['id']==meta['chosen_source_record'])
        entry=RUNTIME/'pretraining/pinder-pkai-v1/entries'/case['id']
        bad={(a,int(n)) for a,n,_,_ in nonprotein_aa};old_points=[];new_points=[];target=[];changed=[]
        for state,name in [(case['ab_state'],assembly['RCSB_own_chain']),(case['ag_state'],assembly['RCSB_antigen_chain'])]:
            query=partner(str(entry),state);original=source[name]
            filtered=[r for r in original if (r['key'][0],r['key'][1]) not in bad]
            old_pairs=matched(query,original);new_pairs=matched(query,filtered)
            old_keys=[(i,tuple(original[j]['key'])) for i,j in old_pairs];new_keys=[(i,tuple(filtered[j]['key'])) for i,j in new_pairs]
            if old_keys!=new_keys:changed.append(name)
            old_points.extend(ca(original)[[j for i,j in old_pairs]]);new_points.extend(ca(filtered)[[j for i,j in new_pairs]])
            target.extend(ca(query)[[i for i,j in old_pairs]])
        written=[r for r in meta['provenance_residues'] if (r['source'][0],r['source'][1]) in bad]
        structure_changed=bool(changed or written)
        if not changed:
            p=np.asarray(old_points);q=np.asarray(target);v=np.asarray(new_points);good=np.isfinite(p).all(1)&np.isfinite(q).all(1)
            ro,to,eo=kabsch(p[good],q[good]);rn,tn,en=kabsch(v[good],q[good])
            if not (np.array_equal(ro,rn) and np.array_equal(to,tn) and eo==en):structure_changed=True
            anchor_audit=dict(matched_source_residue_keys_unchanged=not changed,
                max_anchor_coordinate_difference_A=float(np.max(np.abs(p-v))),
                transform_bit_identical=np.array_equal(ro,rn) and np.array_equal(to,tn),
                recorded_transform_max_abs_difference=float(max(np.max(np.abs(ro-np.asarray(assembly['transform']['rotation']))),np.max(np.abs(to-np.asarray(assembly['transform']['translation']))))),
                nonprotein_residues_written=written)
        else:anchor_audit=dict(changed_anchor_chains=changed,nonprotein_residues_written=written)
    return dict(id=row['id'],source_kind=meta['source_kind'],donor_author=donor,
        old_donor=old_donor,protein_donor=new_donor,old_selected=old_selected,protein_selected=new_selected,
        nonprotein_amino_acids_in_structure_source=nonprotein_aa,terminal_reference_sets_changed=old_refs!=new_refs,
        structure_anchor_audit=anchor_audit,
        excluded_donor_entity_types={str(e):str(types.get(e,'non-polymer/water')) for e in donor_entities-protein},
        affected=bool(structure_changed or old_refs!=new_refs))


def audit_v6c(out,workers):
    require_compute(threads=workers);out=Path(out);entries=read(FV/'manifest.json')['entries']
    with ProcessPoolExecutor(workers) as pool:rows=list(pool.map(audit_selection_case,entries))
    affected=[r for r in rows if r['affected']]
    report=dict(passed=not affected,entries=rows,structures_or_labels_potentially_affected=affected,
        rcsb_entries=sum(r['source_kind']=='rcsb-sequence-kabsch' for r in rows),
        donor_selection_changed=sum(r.get('old_donor')!=r.get('protein_donor') for r in rows),
        component_selection_changed=sum(r.get('old_selected')!=r.get('protein_selected') for r in rows),
        findings={'step1':'read_chains groups author IDs but filters every residue with is_amino_acid; declared_sequences filters polymer entities before author association',
          'step2':'terminal_sites starts with author IDs, then intersects entity_poly; actual donor reference sequence sets compared against polypeptide(L)',
          'step3':'assembled H/L/G atoms and explicit partner metadata; no raw RCSB author-to-label selection',
          'step4':'rcsb_evidence donor AND selected projections fixed; all raw component atoms retained for classify()',
          'component_classifier':'component_inventory uses explicit selected label IDs as distance anchors; no independent author-only selection'},
        policy='Stop before rebuilding if any structure source or teacher-terminal reference can be affected.')
    atomic_json(out/'work/selection-audit.json',report)
    print(json.dumps({k:v for k,v in report.items() if k!='entries'}),flush=True)
    if affected:raise RuntimeError('Structure/label impact requires user review; stop before rebuilding')


def cdr_hits(sequence,reference_sequences,numbered,helper):
    """Every matching reference sequence, retaining genuine pair membership."""
    result={}
    for ref in sorted(reference_sequences):
        best=[0.,0.]
        for q in numbered.get(skey(sequence),[]):
            for r in numbered.get(skey(ref),[]):
                if q['type']!=r['type']:continue
                a,b=helper.cdr_identity(q,r);best=[max(best[0],a),max(best[1],b)]
        if best[0]>=helper.CDR3_MIN-1e-12 or best[1]>=helper.CDRS_MIN-1e-12:
            result[skey(ref)]=dict(cdr3=best[0],cdrs=best[1])
    return result


def fv_leak_components(heavy_hits,light_hits,pairs,exact_heavy=False,exact_light=False):
    paired=[p for p in pairs if p['H'] in heavy_hits and p['L'] in light_hits]
    return dict(heavy=bool(heavy_hits),paired=paired,exact_H=bool(exact_heavy),exact_L=bool(exact_light),
        drop=bool(heavy_hits or paired or exact_heavy or exact_light))


def reference_pairs(seqs,numbered):
    """Explicit antibody partners only; never pair independent best matches."""
    candidates=read(RUNTIME/'universe/combined-split-v1/index.json')['candidates'];held=fasta(RUNTIME/'audits/ab-cdr-gap-v1/heldout.fasta')
    pairs={'validation':[],'heldout':[]};ambiguous=[]
    held_by_reference=defaultdict(set)
    for k,v in held.items():held_by_reference[k.split('|')[0]].add(v)
    def kind(seq):return {d['type'] for d in numbered.get(skey(seq),[])}
    for row in read(FV/'manifest.json')['entries']:
        if row['splits']!=['val']:continue
        m=read(FV/'entries'/row['id']/'structure.json')['assembly']['references']
        pairs['validation'].append(dict(id='Fv:'+row['id'],H=skey(m['H']['sequence']),L=skey(m['L']['sequence']),evidence='step-1 paired variable-domain geometry'))
    with (V5/'pool/state.pkl').open('rb') as f:state=pickle.load(f)
    val_by_pdb=defaultdict(list)
    for rows in state['validation'].values():
        for r in rows:val_by_pdb[r['pdb_id'][:4].lower()].append(set(r['_sequences']))
    for c in candidates:
        chains={r['chain']:r['sequence'] for r in c['chains']};sab=c.get('sabdab') or {}
        h,l=sab.get('Hchain'),sab.get('Lchain')
        if h in chains and l in chains and h!=l and 'H' in kind(chains[h]) and 'L' in kind(chains[l]):
            evidence='SAbDab Hchain/Lchain in same reference';pair=(chains[h],chains[l])
        else:
            side=[chains[k] for k in c['partner_A_chains'] if k in chains]
            hs=set(s for s in side if kind(s)=={'H'});ls=set(s for s in side if kind(s)=={'L'})
            if len(side)==2 and len(hs)==len(ls)==1:pair=(next(iter(hs)),next(iter(ls)));evidence='explicit two-chain antibody partner, one H and one L'
            else:
                if hs and ls:ambiguous.append(c['complex_id'])
                continue
        hs,ls=pair;record=dict(id=c['complex_id'],H=skey(hs),L=skey(ls),evidence=evidence)
        actual=held_by_reference[c['complex_id']]
        if hs in actual and ls in actual:pairs['heldout'].append(record)
        if any(hs in ss and ls in ss for ss in val_by_pdb[c['pdb_id'][:4].lower()]):pairs['validation'].append(record)
    return dict(pairs=pairs,ambiguous_references_not_paired=sorted(set(ambiguous)),
        policy='Only explicit same-reference H/L membership; ambiguous or unpaired references still participate in H-only and exact screening.')


def screen_v6b(out,workers):
    require_compute(threads=workers);out=Path(out);helper=v5_helpers();seqs=read(out/'work/screen-sequences.json')
    if read(out/'registration.json')['version']!='pool-v6b':raise ValueError('screen-v6b requires a newly registered v6b release')
    numbered=helper.load_anarci(out/'work/numbered.json');pair_info=reference_pairs(seqs,numbered);atomic_json(out/'work/reference-pairs.json',pair_info)
    # Sequence hashes contain hexadecimal d's: domain suffix is removed from
    # the RIGHT, never by splitting the sequence hash itself.
    mm=defaultdict(dict)
    for kind in ['H','L']:
        for line in (out/'work'/('heldout-'+kind)/'hits.tsv').read_text().splitlines():
            q,t,identity,qcov,tcov=line.split('\t')
            if float(identity)>=.7 and min(float(qcov),float(tcov))>=.8:mm[q.rsplit('d',1)[0]][t.rsplit('d',1)[0]]=dict(identity=float(identity),qcov=float(qcov),tcov=float(tcov))
    cache={};rows=[];ref_sets={k:set(seqs[k]) for k in ['validation','heldout']}
    for row in read(out/'registration.json')['entries']:
        refs=read(FV/'entries'/row['id']/'structure.json')['assembly']['references'];components={};reasons=[]
        if row['quarantined']:reasons.append('PCA_teacher_quarantine')
        for scope in ['validation','heldout']:
            if scope=='validation' and row['splits']==['val']:continue
            hits={};exact={};detail={}
            for role in ['H','L']:
                seq=refs[role]['sequence'];key=skey(seq);ck=(scope,key)
                if ck not in cache:cache[ck]=cdr_hits(seq,ref_sets[scope],numbered,helper)
                h=dict(cache[ck]);detail[role]=dict(cdr=h,concat_mmseqs=mm[key] if scope=='heldout' else {})
                if scope=='heldout':h.update({k:v for k,v in mm[key].items()})
                hits[role]=h;exact[role]=seq in ref_sets[scope]
                if not numbered.get(key):reasons.append(role+'_CDR_not_numbered')
            comp=fv_leak_components(hits['H'],hits['L'],pair_info['pairs'][scope],exact['H'],exact['L'])
            components[scope]=dict(comp,evidence=detail)
            if comp['heavy']:reasons.append('H_'+scope+'_similarity')
            if comp['paired']:reasons.append('paired_HL_'+scope)
            for role in ['H','L']:
                if exact[role]:reasons.append('exact_'+role+'_'+scope)
        rows.append(dict(row,reasons=sorted(set(reasons)),rule_components=components))
    old={r['id']:r for r in read(V6/'work/screen.json')['entries']};nonquarantine=[r for r in rows if not r['quarantined']]
    # Keep the H thresholds and reference populations exactly as in v6.
    for r in rows:
        for scope in ['validation','heldout']:
            if scope=='validation' and r['splits']==['val']:continue
            previous=old[r['id']]['CDR']['H'];hit=previous[scope]
            expected=bool(hit and hit['leak']) or bool(previous['heldout_mmseqs'] if scope=='heldout' else False)
            if r['rule_components'][scope]['heavy']!=expected:raise AssertionError(('H rule changed',r['id'],scope))
    components_count=Counter(k for r in nonquarantine for k in r['reasons']);exclusive=Counter()
    for r in nonquarantine:
        rs=r['reasons']
        if any(x.startswith('H_') for x in rs):exclusive['heavy_similarity']+=1
        elif any(x.startswith('paired_') for x in rs):exclusive['paired_only']+=1
        elif any(x.startswith('exact_') for x in rs):exclusive['exact_only']+=1
        elif rs:exclusive['other']+=1
        else:exclusive['pass']+=1
    result=dict(entries=rows,version='heavy-or-paired-or-exact-v1',
        policy='H v5 CdrScreen OR heldout concat-CDR; paired H AND L to SAME verified reference; exact full H OR L. L similarity alone allowed.',
        paired_clause_overlaps_heavy_by_definition=True,heavy_rule_identical_to_v6=True,
        validation_candidates_not_compared_to_own_validation_cohort=True,
        overlapping_drop_components=dict(components_count),exclusive_sequence_outcomes=dict(exclusive),
        quarantined=sum(r['quarantined'] for r in rows),kept=sum(not r['reasons'] for r in rows),
        rescued_from_v6=sum(bool(old[r['id']]['reasons']) and not r['reasons'] for r in rows),
        reference_pair_counts={k:len(v) for k,v in pair_info['pairs'].items()})
    atomic_json(out/'work/screen.json',result);print(json.dumps({k:v for k,v in result.items() if k!='entries'}),flush=True)


def read(path):
    with (gzip.open(path,'rt') if str(path).endswith('.gz') else Path(path).open()) as f:return json.load(f)


def tsv(path):
    with Path(path).open() as f:return list(csv.DictReader(f,delimiter='\t'))


def write_tsv(path,rows,columns=None):
    columns=columns or list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('x',newline='') as f:
        writer=csv.DictWriter(f,columns,delimiter='\t',extrasaction='ignore');writer.writeheader();writer.writerows(rows)


def fasta(path):
    out={};key=None
    for line in Path(path).read_text().splitlines():
        if line.startswith('>'):key=line[1:];out[key]=''
        elif key:out[key]+=line.strip()
    return out


def skey(seq):return 's'+hashlib.sha256(seq.encode()).hexdigest()[:20]


def v5_helpers():
    path=REPO/'experiments/4_backbone/scripts/pool-v5/pool_v5.py'
    spec=importlib.util.spec_from_file_location('_fv_pool_v5_reference',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def registration(out):
    require_compute();out=Path(out)
    if (out/'registration.json').exists():raise FileExistsError('release already registered')
    for name in ['work','pool','logs','fv-build','runtime','transfer']:(out/name).mkdir(parents=True,exist_ok=True)
    manifest=read(FV/'manifest.json');verification=read(LABELS/'verification.json')
    if verification['status']!='passed_with_teacher_quarantine':raise ValueError('step 2 not verified')
    with (V5/'pool/state.pkl').open('rb') as f:state=pickle.load(f)
    numbered=read(V5/'pool/anarci.json')['numbered'];numbered.update(read(FV/'build/rcsb-numbered.json')['numbered'])
    validation=set(state['val_sequences']);held=set(fasta(RUNTIME/'audits/ab-cdr-gap-v1/heldout.fasta').values())
    entries=[];queries={};refs={}
    for row in manifest['entries']:
        meta=read(FV/'entries'/row['id']/'structure.json');labelmeta=read(LABELS/'entries'/row['id']/'meta.json')
        role_refs=meta['assembly']['references']
        for role in ['H','L']:
            seq=role_refs[role]['sequence'];refs[skey(seq)]=seq
            # Shared ANARCI evidence from step 1 also covers PINDER donors.
            if skey(seq) not in numbered:numbered[skey(seq)]=role_refs[role]['domains']
            queries[skey(seq)]=seq
            if 'val' in row['splits']:validation.add(seq)
        entries.append(dict(row,quarantined=bool(labelmeta['teacher_errors'])))
    all_sequences=validation|held|set(queries.values())
    needed={skey(s):s for s in all_sequences if skey(s) not in numbered}
    atomic_json(out/'work/numbered-cached.json',dict(numbered=numbered))
    atomic_json(out/'work/screen-sequences.json',dict(validation=sorted(validation),heldout=sorted(held),queries=queries))
    (out/'work/numbering.fasta').write_text(''.join(f'>{k}\n{s}\n' for k,s in sorted(needed.items())))
    inputs=[FV/'manifest.json',FV/'verification.json',LABELS/'manifest.json',LABELS/'verification.json',
        V5/'pool/anarci.json',V5/'pool/state.pkl',RUNTIME/'audits/ab-cdr-gap-v1/heldout.fasta',
        V5/'pool/pool-v5/pinder.tsv',V5/'pool/pool-v5/pinder-val.tsv',
        RUNTIME/'training/pool-v4/pkpdb.tsv',RUNTIME/'training/pool-v4/pkpdb-val.tsv']
    pin={str(p):digest(p) for p in inputs}
    # Step-2 inputs include every original label/evidence/structure used below.
    pin.update(read(LABELS/'manifest.json')['input_pins'])
    code={str(p):digest(p) for p in [Path(__file__),REPO/'experiments/4_backbone/scripts/pool-v5/pool_v5.py']}
    atomic_json(out/'registration.json',dict(version='pool-v6',entries=entries,input_pins=pin,code_pins=code,
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip() if shutil.which('git') else 'e2df623',
        numbering_needed=len(needed),quarantine_policy='drop PCA Fvs and original half-Fv aliases; do not restore the wrong teacher context',
        original_v5_inputs_unchanged=True,no_gpu=True))
    print(json.dumps(dict(entries=len(entries),numbering_needed=len(needed),quarantined=sum(r['quarantined'] for r in entries))),flush=True)


def number(out,workers):
    require_compute(threads=workers);out=Path(out)
    sys.path.insert(0,str(REPO/'benchmarks'))
    from masif_pkpdb_abag import number_chunk
    from functools import partial
    items=sorted(fasta(out/'work/numbering.fasta').items());raw=read(out/'work/numbered-cached.json')['numbered']
    chunks=[items[i:i+32] for i in range(0,len(items),32)]
    with ProcessPoolExecutor(workers) as pool:
        for result in pool.map(partial(number_chunk,details=True),chunks):raw.update(result)
    atomic_json(out/'work/numbered.json',dict(numbered=raw,source='shared masif_pkpdb_abag.number_chunk(details=True)'))
    print(json.dumps(dict(new_sequences=len(items),numbered=len(raw))),flush=True)


def screen(out,workers):
    require_compute(threads=workers);out=Path(out);helper=v5_helpers()
    seqs=read(out/'work/screen-sequences.json');numbered=helper.load_anarci(out/'work/numbered.json')
    validation=helper.CdrScreen(numbered,set(seqs['validation']))
    heldout=helper.CdrScreen(numbered,set(seqs['heldout']))
    # Reproduce the existing held-out concat-CDR MMseqs gate (70% / 80% both),
    # now with ANARCI IMGT domains on both query and reference chains.
    mmseqs=RUNTIME/'audits/foldbench-full-v1/tools/mmseqs/bin/mmseqs';held_hits=defaultdict(list)
    for kind in ['H','L']:
        q={};owners={};targets={}
        for sequence in seqs['queries'].values():
            for i,d in enumerate(numbered.get(skey(sequence),[])):
                if d['type']!=kind:continue
                key=skey(sequence)+'d'+str(i);q[key]=''.join(''.join(a for _,a in sorted(d[c].items())) for c in helper.IMGT);owners[key]=skey(sequence)
        for sequence in seqs['heldout']:
            for i,d in enumerate(numbered.get(skey(sequence),[])):
                if d['type']==kind:targets[skey(sequence)+'d'+str(i)]=''.join(''.join(a for _,a in sorted(d[c].items())) for c in helper.IMGT)
        folder=out/'work'/('heldout-'+kind);folder.mkdir()
        for name,rows in [('q',q),('t',targets)]:
            (folder/(name+'.fasta')).write_text(''.join(f'>{k}\n{v}\n' for k,v in rows.items()))
        if q and targets:
            with (folder/'mmseqs.log').open('w') as log:
                subprocess.run([str(mmseqs),'easy-search',str(folder/'q.fasta'),str(folder/'t.fasta'),str(folder/'hits.tsv'),str(folder/'tmp'),
                    '--min-seq-id','0.3','-c','0.8','--cov-mode','0','--alignment-mode','3','--max-seqs','10000','-s','7.5',
                    '--threads',str(workers),'--format-output','query,target,fident,qcov,tcov'],stdout=log,stderr=subprocess.STDOUT,check=True)
            for line in (folder/'hits.tsv').read_text().splitlines():
                query,target,identity,qcov,tcov=line.split('\t')
                if float(identity)>=.7 and min(float(qcov),float(tcov))>=.8:
                    held_hits[owners[query]].append(dict(target=target,identity=float(identity),qcov=float(qcov),tcov=float(tcov),type=kind))
    rows=[]
    for row in read(out/'registration.json')['entries']:
        meta=read(FV/'entries'/row['id']/'structure.json');reasons=[];hits={}
        if row['quarantined']:reasons.append('PCA_teacher_quarantine')
        for role in ['H','L']:
            sequence=meta['assembly']['references'][role]['sequence'];key=skey(sequence)
            val=validation.nearest(sequence) if 'train' in row['splits'] else None
            held=heldout.nearest(sequence)
            if not numbered.get(key):reasons.append(role+'_CDR_not_numbered')
            if val and (val['leak'] or sequence in seqs['validation']):reasons.append(role+'_validation_CDR_leak')
            if held_hits[key] or (held and held['leak']) or sequence in seqs['heldout']:reasons.append(role+'_heldout_CDR_leak')
            hits[role]=dict(sequence_key=key,validation=val,heldout=held,heldout_mmseqs=held_hits[key])
        rows.append(dict(row,reasons=sorted(set(reasons)),CDR=hits))
    atomic_json(out/'work/screen.json',dict(entries=rows,thresholds=dict(validation='same-type IMGT CDR3 >=0.90 or summed CDR1+2+3 >=0.80, or exact full chain; v5 CdrScreen',
        heldout='same v5 CDR screen plus existing concat-CDR MMseqs >=70% identity and >=80% coverage both'),
        validation_references_include_recovered_H_and_L=True,drop_if_either_chain_leaks=True,
        kept=sum(not r['reasons'] for r in rows),dropped=sum(bool(r['reasons']) for r in rows),reasons=dict(Counter(x for r in rows for x in r['reasons']))))
    print(json.dumps({k:v for k,v in read(out/'work/screen.json').items() if k!='entries'}),flush=True)


def component_lower_bounds(points,contexts):
    """Conservative distance to each context's component union, then union contexts.

    Given d(A,C), d(p,C) >= d(A,C)-min_a|p-a|. Max over anchors within
    one context, min over query atoms, MIN over different component contexts.
    Subtract 0.11 A for legacy one-decimal distance reporting/coordinate noise.
    """
    distances={}
    for context in contexts:
        for cls,data in context.items():
            if not len(data['points']):bound=0.
            else:
                delta=np.linalg.norm(np.asarray(points,float)[:,None]-np.asarray(data['points'],float)[None],axis=-1)
                bound=max(0.,float(np.max(np.asarray(data['distance'])[None]-delta,axis=1).min())-.11)
            distances[cls]=min(distances.get(cls,float('inf')),bound)
    return distances


def source_context(rid):
    from .fv_labels import read_atoms,residues
    from .annotate import SITE_ATOMS
    folder=RUNTIME/'pretraining/pinder-pkai-v1/entries'/rid
    sites=read(folder/'sites.json');res=residues(read_atoms(folder/'AB.cif.gz'));context={}
    for cls,count in read(folder/'meta.json').get('components',{}).items():
        if count:context[cls]=dict(points=[],distance=[])
    for site in sites:
        if not site['eligible']:continue
        a=res[site['chain'],site['resnum'],site['icode']];names=SITE_ATOMS[site['group']]
        if not set(names)<=set(map(str,a.atom_name)):continue
        points=a.coord[np.isin(a.atom_name,names)]
        for cls,d in site['nearest_component_by_class'].items():
            record=context.setdefault(cls,dict(points=[],distance=[]));record['points'].extend(points.tolist());record['distance'].extend([d]*len(points))
    return context,sites,read(folder/'input_atom_mask.json.gz')


def mapped_evidence(evidence,mapping,chain_map,rotation=None,translation=None):
    """Retain deposited sequence positions and gap evidence in output identities."""
    result=dict(atoms=[],sequences=[],defects=[],artificial_terminal_keys=[])
    for row in evidence['atoms']:
        key=tuple(row['key'])
        if key in mapping:result['atoms'].append(dict(row,key=list(mapping[key])))
    for row in evidence['sequences']:
        if row['chain'] in chain_map:result['sequences'].append(dict(row,chain=chain_map[row['chain']]))
    for row in evidence['defects']:
        chain=row.get('chain',row.get('key',[''])[0])
        if chain not in chain_map:continue
        d=copy.deepcopy(row)
        if 'chain' in d:d['chain']=chain_map[chain]
        if 'key' in d:
            if tuple(d['key']) not in mapping:continue
            d['key']=list(mapping[tuple(d['key'])])
        if rotation is not None and d.get('centres'):
            d['centres']=(np.asarray(d['centres'])@rotation.T+translation).tolist()
        result['defects'].append(d)
    result['artificial_terminal_keys']=[list(mapping[tuple(k)]) for k in evidence['artificial_terminal_keys'] if tuple(k) in mapping]
    return result


def rcsb_evidence(meta):
    from biotite.structure.io import pdbx
    from .supervision import inventory
    from .component_mask_policy import classify,CLASSES
    path=FV/'rcsb'/(meta['pdb_id']+'.cif.gz')
    with gzip.open(path,'rt') as f:cif=pdbx.CIFFile.read(f)
    label=pdbx.get_structure(cif,model=1,altloc='occupancy',use_author_fields=False)
    author=pdbx.get_structure(cif,model=1,altloc='occupancy',use_author_fields=True)
    assembly=meta['assembly'];added='L' if meta['chosen_own_family']=='H' else 'H'
    own=assembly['RCSB_partner_chain'];selected_auth={assembly[k] for k in ['RCSB_partner_chain','RCSB_own_chain','RCSB_antigen_chain']}
    selected=protein_label_chains(cif,selected_auth)
    donor=protein_label_chains(cif,[own])
    if not donor:raise ValueError('donor author chain has no polypeptide(L) label chain')
    evidence=inventory(cif,dict(A=donor,B=[]))
    output={tuple(r['source']):tuple(r['output']) for r in meta['provenance_residues'] if r['role']==added}
    # Inventory uses label chain + author residue identity.
    lab_auth={str(l):str(a) for l,a in zip(label.chain_id,author.chain_id)}
    mapping={(lab,*key[1:]):value for key,value in output.items() for lab in donor if lab_auth[lab]==key[0]}
    rotation=np.asarray(assembly['transform']['rotation']);translation=np.asarray(assembly['transform']['translation'])
    mapped=mapped_evidence(evidence,mapping,{c:added for c in donor},rotation,translation)
    components,unknown=classify(label,cif,selected)
    relevant=[c for c in components if c['cls'] in CLASSES and c.get('min_pair_distance') is not None and c['min_pair_distance']<=25.]
    transformed=[dict(c,coordinates=np.asarray(c['coordinates'])@rotation.T+translation) for c in relevant]
    # Ambiguous alternate coordinates are retained as uncertainty, never new
    # observed atoms. The source ANARCI and component data stay unchanged.
    cat=cif.block['atom_site'];alt=cat['label_alt_id'].as_array(str);chain=cat['label_asym_id'].as_array(str)
    nums=cat['auth_seq_id'].as_array(str);ins=cat['pdbx_PDB_ins_code'].as_array(str)
    ambiguous=set()
    for c,n,i,a in zip(chain,nums,ins,alt):
        if c not in donor or a in ('.','?',''):continue
        try:key=(str(c),int(n),'' if i in ('.','?') else str(i))
        except ValueError:continue
        if key in mapping:ambiguous.add(mapping[key])
    return mapped,transformed,int(unknown),ambiguous


def curate_one(args):
    out,row=args;out=Path(out);rid=row['id'];source=FV/'entries'/rid;meta=read(source/'structure.json')
    from .fv_labels import read_atoms,residues
    from .annotate import SITE_ATOMS
    from .pkpdb_pilot_clean import gap_context
    from .long_gap_policy import site_usable
    from .supervision import clearance
    from .component_mask_policy import POLICY,class_trees,nearest_by_class,clear_of_components
    atoms=read_atoms(source/'AB.cif.gz');res=residues(atoms);contexts=[];pieces=[];eligible={};uncertainty=[];ambiguous=set();components=[];unknown=0
    chosen=meta['chosen_source_record'];alias=meta['alias_residue_maps'][chosen]
    own_roles=set(alias['parts']);sources=[(chosen,{tuple(r['original']):tuple(r['output']) for role in own_roles for r in alias['parts'][role]})]
    added='L' if meta['chosen_own_family']=='H' else 'H'
    if meta['source_kind']=='pinder-partner-antigen':
        donor=meta['assembly']['partner_entry'];sources.append((donor,{tuple(r['source']):tuple(r['output']) for r in meta['provenance_residues'] if r['role']==added}))
    for original,mapping in sources:
        context,sites,evidence=source_context(original);contexts.append(context)
        chain_map={k[0]:v[0] for k,v in mapping.items()};piece=mapped_evidence(evidence,mapping,chain_map);pieces.append(piece)
        for s in sites:
            k=(s['chain'],s['resnum'],s['icode'])
            if k in mapping:eligible[(*mapping[k],s['group'])]=bool(s['eligible'])
    if meta['source_kind']=='rcsb-sequence-kabsch':
        piece,components,unknown,ambiguous=rcsb_evidence(meta);pieces.append(piece)
        uncertainty=[d for d in piece['defects'] if d['kind']=='missing_atoms']
    evidence={k:[v for p in pieces for v in p[k]] for k in ['atoms','sequences','defects','artificial_terminal_keys']}
    if len({r['chain'] for r in evidence['sequences']})!=3:raise ValueError('sequence evidence must cover H, L and G')
    gaps,known=gap_context(evidence,res);bykey={tuple(r['key']):r for r in evidence['atoms']}
    trees=class_trees(components);sites=read(LABELS/'entries'/rid/'sites.json');counts=Counter()
    for site in sites:
        key=(site['chain'],site['resnum'],site['icode']);a=res[key];points=a.coord[np.isin(a.atom_name,SITE_ATOMS[site['group']])]
        original=bykey.get(key);ok=bool(known and site['eligible'] and original and not original['missing_atoms'] and key not in ambiguous)
        ok=ok and eligible.get((*key,site['group']),True)
        usable,reason=site_usable(points,ok,gaps) if len(points) else (False,'no_functional_atoms')
        # Recovered raw side chains were not PDB2PQR-repaired. Keep pKAI
        # queries outside their uncertain 8 A envelopes + 15 A teacher cutoff.
        if usable and any(clearance(points,d)<15. for d in uncertainty):usable=False;reason='near_unrepaired_donor_atoms'
        distances=component_lower_bounds(points,contexts) if len(points) else {}
        for cls,d in nearest_by_class(points,trees).items():distances[cls]=min(distances.get(cls,float('inf')),d)
        train=usable and not unknown and clear_of_components(distances,POLICY['train_radii_A'])
        evaluation=usable and not unknown and clear_of_components(distances,POLICY['eval_radii_A'])
        site.update(eligible=ok,train_mask=bool(train),eval_mask=bool(evaluation),gap_rule=reason,
            nearest_component_by_class={k:round(v,4) for k,v in distances.items()},mask_status='curated_pool_v6',
            mask_policy='long-gap-v1 + mask-all-v1; union source contexts; incomplete donor envelopes excluded')
        counts[reason]+=1;counts['train_sites']+=train;counts['eval_sites']+=evaluation
    destination=out/'fv-build'/FV_REL/'entries'/rid;destination.mkdir(parents=True,exist_ok=False)
    shutil.copy2(source/'AB.cif.gz',destination/'AB.cif.gz');shutil.copy2(LABELS/'entries'/rid/'labels.json',destination/'labels.json')
    atomic_json(destination/'sites.json',sites)
    labelmeta=read(LABELS/'entries'/rid/'meta.json')
    atomic_json(destination/'meta.json',dict(labelmeta,mask_status='curated_pool_v6',source_curated_from=str(LABELS/'entries'/rid),
        step2_sites_sha256=digest(LABELS/'entries'/rid/'sites.json'),curation_counts=dict(counts)))
    with gzip.open(destination/'input_atom_mask.json.gz','wt') as f:json.dump(evidence,f)
    from pkatrain.gqt_paired_pinder import _paired_rows
    split=row['splits'][0];paired=_paired_rows(destination,split);interfaces=sum(s['interface'] for s in paired)
    result=dict(row,counts=dict(counts),paired_sites=len(paired),paired_interface_sites=interfaces,
        eligible=bool(paired and interfaces),unknown_components=unknown,
        source_hashes={n:digest(destination/n) for n in ['AB.cif.gz','labels.json','sites.json','meta.json','input_atom_mask.json.gz']})
    atomic_json(destination/'curation.json',result);return result


def curate(out,workers):
    require_compute(threads=workers);out=Path(out);entries=[r for r in read(out/'work/screen.json')['entries'] if not r['reasons']]
    with ProcessPoolExecutor(workers) as pool:rows=list(pool.map(curate_one,[(str(out),r) for r in entries]))
    atomic_json(out/'work/curation.json',dict(entries=rows,kept=sum(r['eligible'] for r in rows),
        no_supervision=[r['id'] for r in rows if not r['eligible']]))
    print(json.dumps(dict(curated=len(rows),kept=sum(r['eligible'] for r in rows),train_sites=sum(r['counts']['train_sites'] for r in rows))),flush=True)


def no_supervision_cause(folder,row):
    """Disjoint final blocking stage for interface supervision, with evidence."""
    evidence=read(folder/'input_atom_mask.json.gz');sites=read(folder/'sites.json');inter=[s for s in sites if s['interface']]
    bad=[s for s in evidence['sequences'] if s['sequence_source']!='entity_poly_canonical']
    if bad:cause='noncanonical_sequence_evidence_including_nonprotein_entities'
    elif not inter:cause='no_interface_candidate_sites'
    elif any(s['gap_rule']=='usable' for s in inter):
        mask='train_mask' if row['splits']==['train'] else 'eval_mask'
        cause='missing_paired_interface_labels' if any(s[mask] for s in inter) else 'component_clearance_blocks_remaining_interface_sites'
    elif any(s['eligible'] for s in inter):cause='gap_masks_block_remaining_interface_sites'
    else:cause='source_or_functional_atom_eligibility'
    return dict(cause=cause,noncanonical_sequence_evidence=bad,
        interface_gap_rules=dict(Counter(s['gap_rule'] for s in inter)),
        paired_sites=row['paired_sites'],paired_interface_sites=row['paired_interface_sites'])


def curate_v6b(out,workers):
    require_compute(threads=workers);out=Path(out)
    if read(out/'registration.json')['version']!='pool-v6b':raise ValueError('curate-v6b requires v6b')
    old={r['id']:r for r in read(V6/'work/curation-ready.json')['entries']}
    candidates=[r for r in read(out/'work/screen.json')['entries'] if not r['reasons']];rows={};new=[]
    for row in candidates:
        rid=row['id']
        if rid in old:
            source=V6/'fv-build'/FV_REL/'entries'/rid;dest=out/'fv-build'/FV_REL/'entries'/rid
            shutil.copytree(source,dest);rows[rid]=dict(old[rid],**row)
        else:new.append(row)
    with ProcessPoolExecutor(workers) as pool:
        for row in pool.map(curate_one,[(str(out),r) for r in new]):rows[row['id']]=row
    ordered=[rows[r['id']] for r in candidates]
    preserved=[r['id'] for r in old.values() if not r['eligible']]
    if any(rid not in rows or rows[rid]['eligible'] for rid in preserved):raise AssertionError('v6 quality exclusions changed')
    audit=[]
    for r in ordered:
        if r['eligible'] or 'topology_error' in r:continue
        detail=no_supervision_cause(out/'fv-build'/FV_REL/'entries'/r['id'],r)
        audit.append(dict(id=r['id'],split=r['splits'][0],from_v6=r['id'] in old,**detail))
    atomic_json(out/'work/no-supervision-causes.json',dict(entries=audit,
        v6_41=dict(Counter(r['cause'] for r in audit if r['from_v6'])),
        additional=dict(Counter(r['cause'] for r in audit if not r['from_v6'])),
        policy='Existing 41 exclusions and missing-O exclusion frozen; identical preparation/masking policy on newly admitted Fvs.'))
    atomic_json(out/'work/curation.json',dict(entries=ordered,kept=sum(r['eligible'] for r in ordered),
        no_supervision=[r['id'] for r in ordered if not r['eligible'] and 'topology_error' not in r],
        reused_curation=len(candidates)-len(new),new_curation=len(new)))
    print(json.dumps(dict(curated=len(ordered),reused=len(candidates)-len(new),new=len(new),
        usable_before_new_topology_checks=sum(r['eligible'] for r in ordered),
        quality_causes={k:v for k,v in read(out/'work/no-supervision-causes.json').items() if k!='entries'})),flush=True)


def curate_v6c(out,workers):
    require_compute(threads=workers);out=Path(out)
    if not read(out/'work/selection-audit.json')['passed']:raise ValueError('structures/labels audit must pass before rebuilding')
    previous={r['id']:r for r in ready_curated(V6B)['entries']};origins=read(V6B/'work/assembly.json')['selected_source']
    candidates=[r for r in read(out/'work/screen.json')['entries'] if not r['reasons']];rows={};tasks=[];reuse={}
    for row in candidates:
        rid=row['id']
        if row['source_kind']=='pinder-partner-antigen':
            shutil.copytree(V6B/'fv-build'/FV_REL/'entries'/rid,out/'fv-build'/FV_REL/'entries'/rid)
            rows[rid]=dict(previous[rid],**row)
            if previous[rid]['eligible']:reuse[rid]=origins[rid]
        else:tasks.append(row)
    with ProcessPoolExecutor(workers) as pool:
        for row in pool.map(curate_one,[(str(out),r) for r in tasks]):rows[row['id']]=row
    ordered=[rows[r['id']] for r in candidates];audit=[]
    for row in ordered:
        folder=out/'fv-build'/FV_REL/'entries'/row['id']
        old=V6B/'fv-build'/FV_REL/'entries'/row['id']
        for name in ['AB.cif.gz','labels.json']:
            if digest(folder/name)!=digest(old/name):raise AssertionError(('structure/label changed',row['id'],name))
        if not row['eligible'] and 'topology_error' not in row and 'capacity_error' not in row:
            audit.append(dict(id=row['id'],split=row['splits'][0],**no_supervision_cause(folder,row)))
    atomic_json(out/'work/reuse-fv-records.json',reuse)
    atomic_json(out/'work/no-supervision-causes.json',dict(entries=audit,counts=dict(Counter(r['cause'] for r in audit)),
        policy='Correct protein-entity evidence selection; original gap, component and atom-completeness thresholds unchanged.'))
    atomic_json(out/'work/curation.json',dict(entries=ordered,kept=sum(r['eligible'] for r in ordered),
        reused_curation=len(reuse),rcsb_evidence_rebuilt=len(tasks),structures_labels_unchanged=True))
    print(json.dumps(dict(candidates=len(ordered),rcsb_recurated=len(tasks),PINDER_feature_records_reused=len(reuse),
        usable_before_topology_capacity=sum(r['eligible'] for r in ordered),
        no_supervision=dict(Counter(r['cause'] for r in audit)))),flush=True)


def recovery_report(out,workers):
    require_compute(threads=workers);out=Path(out);current=ready_curated(out);by={r['id']:r for r in current['entries']}
    old_causes=read(V6B/'work/no-supervision-causes.json')['entries']
    inventory_ids={r['id'] for r in old_causes if r['cause'].startswith('noncanonical_sequence')}
    previous={r['id']:r for r in ready_curated(V6B)['entries']};remaining=[];all_drops=[]
    for row in current['entries']:
        folder=out/'fv-build'/FV_REL/'entries'/row['id']
        if row['id'] in inventory_ids:
            evidence=read(folder/'input_atom_mask.json.gz')
            if any(s['sequence_source']!='entity_poly_canonical' for s in evidence['sequences']):raise AssertionError(('sequence contamination remains',row['id']))
        if row['eligible']:continue
        if 'topology_error' in row:detail=dict(cause='topology',detail=row['topology_error'])
        elif 'capacity_error' in row:detail=dict(cause='capacity',detail=row['capacity_error'])
        else:detail=no_supervision_cause(folder,row)
        result=dict(id=row['id'],split=row['splits'][0],**detail);all_drops.append(result)
        if row['id'] in inventory_ids:remaining.append(result)
    lost=[rid for rid,r in previous.items() if r['eligible'] and not by[rid]['eligible']]
    report=dict(passed=True,inventory_failures_in_v6b=len(inventory_ids),all_148_have_canonical_protein_only_sequence_evidence=True,
        recovered_from_148=sum(by[r]['eligible'] for r in inventory_ids),
        recovered_148_by_split=dict(Counter(by[r]['splits'][0] for r in inventory_ids if by[r]['eligible'])),
        remaining_from_148=remaining,remaining_148_by_cause=dict(Counter(r['cause'] for r in remaining)),
        all_remaining_drops=all_drops,all_remaining_drops_by_cause=dict(Counter(r['cause'] for r in all_drops)),
        previous_159_lost=lost,newly_usable=sum(r['eligible'] and not previous[r['id']]['eligible'] for r in current['entries']),
        total_Fvs=sum(r['eligible'] for r in current['entries']),
        unchanged_leak_screen=digest(out/'work/screen.json')==digest(V6B/'work/screen.json'))
    if lost:raise AssertionError(('previously usable Fvs lost',lost))
    atomic_json(out/'work/recovery.json',report)
    print(json.dumps({k:v for k,v in report.items() if k not in ['remaining_from_148','all_remaining_drops']}),flush=True)


def pool_rows(out):
    """Replace every attempted Fab alias, never silently restore a failed Fv."""
    audit=read(FV/'build/audit.json');removed={r['id'] for r in audit['cases']}
    old={s:tsv(V5/'pool/pool-v5'/('pinder.tsv' if s=='train' else 'pinder-val.tsv')) for s in ['train','val']}
    by_id={r['id']:r for rows in old.values() for r in rows};new={s:[dict(r) for r in rows if r['id'] not in removed] for s,rows in old.items()}
    for r in ready_curated(out)['entries']:
        if not r['eligible']:continue
        meta=read(FV/'entries'/r['id']/'structure.json');aliases=[by_id[c] for c in r['source_record_ids']]
        split=r['splits'][0];chosen=by_id[meta['chosen_source_record']]
        uids=sorted({p.rsplit('_',1)[1] for c in r['source_record_ids'] for p in c.split('--')})
        if meta['source_kind']=='pinder-partner-antigen':uids=sorted(set(uids)|{p.rsplit('_',1)[1] for p in meta['assembly']['partner_entry'].split('--')})
        row=dict(chosen,id=r['id'],n_res=sum(r['observed_residues'].values()),
            labelled_sites=r['paired_sites'],labelled_interface_sites=r['paired_interface_sites'],
            eval_interface_sites=r['paired_interface_sites'] if split=='val' else '',side_a='0',uniprots=json.dumps(uids),
            source_groups=json.dumps(sorted({a['group'] for a in aliases})),source_record_ids=json.dumps(r['source_record_ids']),unit='Fv')
        if split=='train':row['min_fraction']=min(float(a['min_fraction']) for a in aliases)
        new[split].append(row)
    return old,new


def prepare_pool(out,workers):
    require_compute(threads=workers);out=Path(out);old,new=pool_rows(out)
    for split,rows in new.items():write_tsv(out/'pool'/('pinder.tsv' if split=='train' else 'pinder-val.tsv'),rows)
    for name in ['pkpdb.tsv','pkpdb-val.tsv','pkpdb-chain-clusters.tsv']:
        source=RUNTIME/'training/pool-v4'/name
        if source.exists():shutil.copy2(source,out/'pool'/name)
    version=read(out/'registration.json')['version'];cohorts=[('v5',old),(version.removeprefix('pool-'),new)]
    for name,path in comparison_releases(out):cohorts.insert(1,(name,{s:tsv(path/'pool'/('pinder.tsv' if s=='train' else 'pinder-val.tsv')) for s in ['train','val']}))
    atomic_json(pool_manifest(out),dict(version=version,base=str(V5/'pool/pool-v5'),
        CDR=read(out/'work/screen.json'),curation=ready_curated(out),
        quarantine_policy=read(out/'registration.json')['quarantine_policy'],pkpdb='unchanged pool-v4',
        counts={v:{s:dict(Counter(r['stratum'] for r in rows)) for s,rows in value.items()} for v,value in cohorts}))
    # Existing production modules use this historical path. It points only to
    # the newly built v6 table; original pool-v4/v5 files remain read-only.
    for root in [out/'runtime',out/'fv-build']:
        p=root/'training/pool-v4';p.mkdir(parents=True)
        for split,rows in new.items():
            selected=rows if root.name=='runtime' else [r for r in rows if r.get('unit')=='Fv']
            write_tsv(p/('pinder.tsv' if split=='train' else 'pinder-val.tsv'),selected)
        for name in ['pkpdb.tsv','pkpdb-val.tsv','pkpdb-chain-clusters.tsv']:
            if (out/'pool'/name).exists():shutil.copy2(out/'pool'/name,p/name)
        shutil.copy2(pool_manifest(out),p/'pool-v4.json')
    print(json.dumps(read(pool_manifest(out))['counts']),flush=True)


def build_new_fvs(out,workers):
    """Build only newly admitted views; reuse all 102 existing v6 Fv records."""
    require_compute(threads=workers);out=Path(out)
    version=read(out/'registration.json')['version']
    if version not in ['pool-v6b','pool-v6c']:raise ValueError('build-new requires v6b or v6c')
    root=out/'fv-new';p=root/'training/pool-v4';p.mkdir(parents=True)
    (root/'pretraining').symlink_to(out/'fv-build/pretraining',target_is_directory=True)
    from pkatrain import production_graphs as pg,production_loading as pl,production_inputs as pi
    from pkatrain import production_sidechains as ps,production_aux as pa,production_residue as pr
    previous=set(read(out/'work/reuse-fv-records.json')) if version=='pool-v6c' else {r['id'] for r in read(pg.output(V6/'fv-build','pinder')/'store-v2/records.json')}
    for name in ['pinder.tsv','pinder-val.tsv']:
        rows=tsv(out/'fv-build/training/pool-v4'/name);write_tsv(p/name,[r for r in rows if r['id'] not in previous],list(rows[0]))
    shutil.copy2(pool_manifest(out),p/'pool-v4.json');os.environ['PKABENCH_RUNTIME']=str(root);pg.write_ids(root,'pinder')
    cached=out/'attempts/pre-capacity/fv-new/training/gqt-production-v2/pinder/store-v2'
    if cached.exists():
        store=pg.ProductionStore(cached);by={r['id']:r for r in read(cached/'records.json')};records=[by[c] for c,_ in pg.ids(root,'pinder')]
        def blobs():
            for r in records:
                i=store.by_id[r['id']];a,b=map(int,store.offsets[i:i+2]);yield os.pread(store.fd,b-a,a)
        pg._write_store(pg.output(root,'pinder'),'pinder',records,store.metadata['dtypes'],blobs(),{},workers);store.close()
    else:
        with ProcessPoolExecutor(workers) as pool:list(pool.map(_shard,[(str(root),i,workers) for i in range(workers)]))
        pg.pack(root,'pinder',workers)
    pl.build_manifest(root,'pinder',workers=workers)
    pi.build_backbone(root,'pinder',workers);ps.build(root,'pinder',workers);pa.build(root,workers);pr.build(root,workers)
    records=read(pg.output(root,'pinder')/'store-v2/records.json')
    if len(records)!=len(pg.ids(root,'pinder')):raise AssertionError('new Fv graph skipped')
    print(json.dumps(dict(new_Fv_records=len(records),previous_Fv_records_reused=len(previous))),flush=True)


def build_fv(out,workers):
    require_compute(threads=workers);out=Path(out);root=out/'fv-build';os.environ['PKABENCH_RUNTIME']=str(root)
    from pkatrain import production_graphs as pg,production_loading as pl,production_inputs as pi
    from pkatrain import production_sidechains as ps,production_aux as pa,production_residue as pr
    pg.write_ids(root,'pinder')
    with ProcessPoolExecutor(workers) as pool:list(pool.map(_shard,[(str(root),i,workers) for i in range(workers)]))
    pg.pack(root,'pinder',workers);pl.build_manifest(root,'pinder',workers=workers)
    pi.build_backbone(root,'pinder',workers);ps.build(root,'pinder',workers);pa.build(root,workers);pr.build(root,workers)
    stored=read(pg.output(root,'pinder')/'store-v2/records.json')
    if len(stored)!=sum(r['eligible'] for r in read(out/'work/curation-ready.json')['entries']):raise AssertionError('Fv records skipped in graph build')
    print(json.dumps(dict(Fv_records=len(stored),tables=TABLES)),flush=True)


def _shard(arg):
    from pkatrain.production_graphs import build_shard
    root,i,workers=arg;return build_shard(root,'pinder',i,workers)


def preflight(out,workers):
    require_compute(threads=workers);out=Path(out)
    from jaxpropka.topology import load_topology
    from .fv_labels import read_atoms
    rows=read(out/'work/curation.json')['entries']
    with tarfile.open(out/'work/preflight-source-receipts.tar.gz','x:gz') as archive:
        for row in rows:
            for name in ['meta.json','curation.json']:
                p=out/'fv-build'/FV_REL/'entries'/row['id']/name
                archive.add(p,arcname=str(p.relative_to(out)),recursive=False)
    for r in rows:
        if not r['eligible']:continue
        try:load_topology(read_atoms(out/'fv-build'/FV_REL/'entries'/r['id']/'AB.cif.gz'),gap_policy='cap',freeze_disulfides=True)
        except ValueError as exc:r.update(eligible=False,topology_error=str(exc))
    for r in rows:curated_metadata(out,r)
    atomic_json(out/'work/curation-ready.json',dict(entries=rows,kept=sum(r['eligible'] for r in rows),
        topology_drops={r['id']:r['topology_error'] for r in rows if 'topology_error' in r}))
    print(json.dumps({k:v for k,v in read(out/'work/curation-ready.json').items() if k!='entries'}),flush=True)


def capacity_check(out,workers):
    require_compute(threads=workers);out=Path(out)
    from jaxpropka.topology import load_topology
    from .fv_labels import read_atoms
    from pkatrain.loading import PRODUCTION
    data=read(out/'work/curation-ready.json');drops={r['id']:r['capacity_error'] for r in data['entries'] if 'capacity_error' in r}
    archive=out/'work/pre-capacity-source-receipts.tar.gz'
    with tarfile.open(archive,'x:gz') as z:
        for r in data['entries']:
            if not r['eligible']:continue
            folder=out/'fv-build'/FV_REL/'entries'/r['id'];n=load_topology(read_atoms(folder/'AB.cif.gz'),gap_policy='cap',freeze_disulfides=True).n_residues
            if n<=PRODUCTION.bounds[-1]:continue
            for name in ['meta.json','curation.json']:z.add(folder/name,arcname=str((folder/name).relative_to(out)),recursive=False)
            r.update(eligible=False,capacity_error=dict(residues=n,maximum=PRODUCTION.bounds[-1]));drops[r['id']]=r['capacity_error'];curated_metadata(out,r)
    data.update(kept=sum(r['eligible'] for r in data['entries']),capacity_drops=drops)
    atomic_json(out/'work/curation-ready-capacity.json',data);print(json.dumps(dict(kept=data['kept'],capacity_drops=drops)),flush=True)


def curated_metadata(out,row):
    """Separate inherited teacher receipts from this copy's actual outputs."""
    folder=out/'fv-build'/FV_REL/'entries'/row['id'];meta=read(folder/'meta.json')
    meta.setdefault('source_teacher_outputs',meta['outputs'])
    meta.setdefault('source_teacher_training_enabled',meta['training_enabled'])
    meta['training_enabled']=bool(row['eligible'] and row['splits']==['train'])
    meta['evaluation_enabled']=bool(row['eligible'] and row['splits']==['val'])
    meta['outputs']={n:digest(folder/n) for n in ['AB.cif.gz','labels.json','sites.json','input_atom_mask.json.gz']}
    atomic_json(folder/'meta.json',meta);row['source_hashes']['meta.json']=digest(folder/'meta.json')
    atomic_json(folder/'curation.json',row)


def finalize_provenance(out,workers):
    """Repair this run's copied receipts; no coordinate, site or array changes.

    Fresh builds finalize these fields in preflight. Preserve this earlier
    build's receipts and refresh the certificate links without copying the
    80 GB payload again. All payload hashes remain exactly unchanged.
    """
    require_compute(threads=workers);out=Path(out)
    from pkatrain.production_graphs import output
    roots=[out/'fv-build',out/'runtime'];datasets=[output(r,'pinder') for r in roots]
    rows=read(out/'work/curation-ready.json');paths=[out/'work/curation-ready.json',out/'pool/pool-v6.json',out/'work/assembly.json',out/'work/copy-blocks.json']
    paths += [out/'fv-build'/FV_REL/'entries'/r['id']/n for r in rows['entries'] for n in ['meta.json','curation.json']]
    for root,p in zip(roots,datasets):
        paths += [root/'training/pool-v4/pool-v4.json',p/'ids.json',p/'store-v2/metadata.json',p/'store-v2/verification.json',p/'manifest-v1.json']
        paths += [p/n/'verification.json' for n in TABLES]
    archive=out/'work/pre-finalization-receipts.tar.gz'
    with tarfile.open(archive,'x:gz') as z:
        for p in paths:z.add(p,arcname=str(p.relative_to(out)),recursive=False)
    invariant={str(p):digest(p) for p in [out/'fv-build'/FV_REL/'entries'/r['id']/n for r in rows['entries'] for n in ['AB.cif.gz','labels.json','sites.json','input_atom_mask.json.gz']]}
    binary_hashes={str(p):read(p/'store-v2/verification.json')['files']['records.bin'] for p in datasets}
    for row in rows['entries']:curated_metadata(out,row)
    atomic_json(out/'work/curation-ready.json',rows)
    pool=read(out/'pool/pool-v6.json');pool['curation']=rows;atomic_json(out/'pool/pool-v6.json',pool)
    for root,p in zip(roots,datasets):
        shutil.copy2(out/'pool/pool-v6.json',root/'training/pool-v4/pool-v4.json')
        ids=read(p/'ids.json');ids['sources']['training/pool-v4/pool-v4.json']=digest(root/'training/pool-v4/pool-v4.json');atomic_json(p/'ids.json',ids)
        md=read(p/'store-v2/metadata.json');md['ids_sha256']=digest(p/'ids.json');atomic_json(p/'store-v2/metadata.json',md)
        cert=read(p/'store-v2/verification.json');cert['files']['metadata.json']=digest(p/'store-v2/metadata.json')
        if p==datasets[1]:cert['source_certificates'][str(datasets[0]/'store-v2')]=digest(datasets[0]/'store-v2/verification.json')
        atomic_json(p/'store-v2/verification.json',cert)
        manifest=read(p/'manifest-v1.json');manifest['store_verification_sha256']=digest(p/'store-v2/verification.json');atomic_json(p/'manifest-v1.json',manifest)
        for name in TABLES:
            cert=read(p/name/'verification.json')
            if p==datasets[0]:cert['manifest_sha256']=digest(p/'manifest-v1.json')
            else:cert['sources'][str(datasets[0])]=digest(datasets[0]/name/'verification.json')
            atomic_json(p/name/'verification.json',cert)
    for name,key in [('assembly.json','source_verifications'),('copy-blocks.json','sources')]:
        path=out/'work'/name;data=read(path);target=str(datasets[0]) if name=='assembly.json' else str(datasets[0]/'store-v2')
        data[key][target]=digest(datasets[0]/'store-v2/verification.json');atomic_json(path,data)
    if any(digest(p)!=h for p,h in invariant.items()):raise AssertionError('coordinate/label/site/evidence changed')
    if any(read(Path(p)/'store-v2/verification.json')['files']['records.bin']!=h for p,h in binary_hashes.items()):raise AssertionError('payload hash changed')
    atomic_json(out/'work/provenance-finalized.json',dict(passed=True,entries=len(rows['entries']),
        archived_receipts_sha256=digest(archive),coordinate_label_site_evidence_hashes_unchanged=len(invariant),
        packed_payload_hashes_unchanged=binary_hashes,policy='Only copied metadata, readiness flags and certificate links refreshed; upstream teacher receipts preserved.'))
    print(json.dumps(read(out/'work/provenance-finalized.json')),flush=True)


def merge_table(destination,name,records,origins):
    """Copy already verified table rows in store order without numeric changes."""
    dest=destination/name;dest.mkdir();sources={}
    for origin in set(origins.values()):
        folder=origin/name;ids=read(folder/'ids.json')
        arrays={p.stem:np.load(p,mmap_mode='r') for p in folder.glob('*.npy')}
        sources[origin]=(dict(zip(ids,range(len(ids)))),arrays)
    ids=[r['id'] for r in records];lengths=[];pair_lengths=[]
    for cid in ids:
        by,a=sources[origins[cid]];k=by[cid];lengths.append(int(a['offsets'][k+1]-a['offsets'][k]))
        if name=='residue-rsa-v1':pair_lengths.append(int(a['pair_offsets'][k+1]-a['pair_offsets'][k]))
    offsets=np.cumsum([0]+lengths,dtype=np.int64);np.save(dest/'offsets.npy',offsets)
    if pair_lengths:pair_offsets=np.cumsum([0]+pair_lengths,dtype=np.int64);np.save(dest/'pair_offsets.npy',pair_offsets)
    fields={'backbone-v1':['features'],'sidechains-v1':['features'],'contacts-v1':['scores'],
        'residue-rsa-v1':['rsa','chain','side','pair_i','pair_j','pair_d']}[name]
    for field in fields:
        sample=next(a.get(field,a.get('chain')) for _,a in sources.values())
        ispair=field.startswith('pair_');off=pair_offsets if ispair else offsets
        arr=np.lib.format.open_memmap(dest/(field+'.npy'),mode='w+',dtype=np.int16 if field=='side' else sample.dtype,
            shape=(int(off[-1]),)+sample.shape[1:])
        for i,cid in enumerate(ids):
            by,a=sources[origins[cid]];k=by[cid];source_off=a['pair_offsets'] if ispair else a['offsets']
            value=a.get(field,a.get('chain'))[source_off[k]:source_off[k+1]]
            arr[off[i]:off[i+1]]=value
            # Exact includes NaN payloads and float rounding from the original build.
            if arr[off[i]:off[i+1]].tobytes()!=np.asarray(value,dtype=arr.dtype).tobytes():raise AssertionError((cid,field))
        arr.flush();del arr
    atomic_json(dest/'ids.json',ids)
    atomic_json(dest/'verification.json',dict(version=name,structures=len(ids),passed=True,legacy_rows_byte_identical=True,
        nodes_or_sites=int(offsets[-1]),**({'free_unit':'side'} if name=='residue-rsa-v1' else {}),
        files={p.name:digest(p) for p in sorted(dest.iterdir())},sources={str(p):digest(p/name/'verification.json') for p in sources}))


def assemble(out,workers):
    require_compute(threads=workers);out=Path(out);root=out/'runtime'
    from pkatrain import production_graphs as pg,production_loading as pl
    base=out/'inputs/base-pinder';extra=V5/'rt-new/training/gqt-production-v2/pinder';fv=pg.output(out/'fv-build','pinder')
    sources=[base,extra,fv]
    version=read(out/'registration.json')['version']
    if version=='pool-v6b':sources=[base,extra,pg.output(V6/'fv-build','pinder'),pg.output(out/'fv-new','pinder')]
    elif version=='pool-v6c':sources=[base,extra,*sorted({Path(p) for p in read(out/'work/reuse-fv-records.json').values()}),pg.output(out/'fv-new','pinder')]
    stores={p:pg.ProductionStore(p/'store-v2') for p in sources}
    if any(s.metadata['dtypes']!=stores[base].metadata['dtypes'] or s.fields!=stores[base].fields for s in stores.values()):raise ValueError('source store schema differs')
    metas={p:{r['id']:r for r in read(p/'store-v2/records.json')} for p in stores}
    chains={p:(dict(zip(read(p/'residue-rsa-v1/ids.json'),range(len(stores[p].ids)))),
        np.load(p/'residue-rsa-v1/offsets.npy',mmap_mode='r'),np.load(p/'residue-rsa-v1/chain.npy',mmap_mode='r')) for p in stores}
    listing=pg.write_ids(root,'pinder')['ids'];records=[];origins={};legacy=0
    for cid,split in listing:
        candidates=[p for p in stores if cid in stores[p].by_id]
        if not candidates:raise ValueError(('missing legacy record',cid))
        p=candidates[-1];origins[cid]=p;r=dict(metas[p][cid],split=split)
        if 'chain_codes' not in r:
            by,offset,chain=chains[p];k=by[cid]
            r['chain_codes']=chain[offset[k]:offset[k+1]].tolist()
        records.append(r);legacy+='__fv__' not in cid
    # Plan only: copying opaque bytes is a file-server operation. Numerical
    # Fv validation and table assembly remain separate CPU allocation phases.
    dest=pg.output(root,'pinder')/'store-v2';dest.mkdir();blocks=[];offsets=[0]
    for r in records:
        p=origins[r['id']];store=stores[p];i=store.by_id[r['id']];a,b=map(int,store.offsets[i:i+2])
        blocks.append([str(p/'store-v2/records.bin'),a,b-a]);offsets.append(offsets[-1]+b-a)
    np.savez(dest/'index.npz',ids=np.asarray([r['id'] for r in records]),dims=np.asarray([[r[d] for d in pg.DIMS] for r in records],np.int32),offsets=np.asarray(offsets,np.int64))
    atomic_json(dest/'records.json',records)
    dtypes=stores[base].metadata['dtypes'];fields=pg.FIELDS['pinder']
    atomic_json(dest/'metadata.json',dict(stores[base].metadata,structures=len(records),skipped=[],
        ids_sha256=digest(pg.output(root,'pinder')/'ids.json'),sites=sum(r['q'] for r in records),compressed_bytes=offsets[-1],
        raw_bytes=sum(sum(int(np.prod(pg.shape(f,*(r[d] for d in pg.DIMS))))*np.dtype(dtypes[f]).itemsize for f in fields) for r in records)))
    atomic_json(out/'work/copy-blocks.json',dict(blocks=blocks,sources={str(p/'store-v2'):digest(p/'store-v2/verification.json') for p in stores}))
    # Weight means are copied from the exact records' verified manifests. This
    # avoids decoding every unchanged record solely to compute the same mean.
    means={p:{r['id']:r for r in read(p/'manifest-v1.json')['records']} for p in stores}
    pool={r['id']:r for r in tsv(out/'pool/pinder.tsv')};rows=[]
    for r in records:
        prior=means[origins[r['id']]][r['id']]
        row={k:r[k] for k in ['id','split',*pg.DIMS]};row['residue_side']=r.get('residue_side',r['chain_codes'])
        if 'component_id' in r:row['component_id']=r['component_id']
        row.update({k:prior[k] for k in ['w_burial_mean','w_interface_mean']})
        if r['split']=='train':row['min_fraction']=float(pool[r['id']]['min_fraction'])
        rows.append(row)
    atomic_json(out/'work/manifest-planned.json',dict(version=pg.VERSION,dataset='pinder',store=str(dest),
        pool=str(root/'training/pool-v4/pinder.tsv'),pool_sha256=digest(root/'training/pool-v4/pinder.tsv'),
        bucket_policy=pl.PRODUCTION.to_json(),capacities=pl.PRODUCTION.capacities(rows),records=rows,test_data_included=False))
    for s in stores.values():s.close()
    atomic_json(out/'work/assembly.json',dict(records=len(records),legacy_records_byte_identical=legacy,Fv_records=len(records)-legacy,
        source_verifications={str(p):digest(p/'store-v2/verification.json') for p in stores},
        selected_source={cid:str(p) for cid,p in origins.items()}))
    print(json.dumps(dict(records=len(records),legacy_records_byte_identical=legacy,Fv_records=len(records)-legacy)),flush=True)


def copy_payload(out):
    """File operations only: copy pinned compressed blocks and certify readback."""
    from pkatrain.production_graphs import output
    out=Path(out);plan=read(out/'work/copy-blocks.json');dest=output(out/'runtime','pinder')/'store-v2'
    if (dest/'records.bin').exists() or (dest/'verification.json').exists():raise FileExistsError(dest)
    for source,expected in plan['sources'].items():
        source=Path(source)
        if digest(source/'verification.json')!=expected:raise ValueError('source certificate changed')
        certificate=read(source/'verification.json')
        for name,sha in certificate['files'].items():
            if digest(source/name)!=sha:raise ValueError(('source bytes differ',source,name))
    handles={};stream_hash=hashlib.sha256();pending=dest/'records.bin.pending'
    try:
        with pending.open('xb') as f:
            for source,offset,length in plan['blocks']:
                if source not in handles:handles[source]=os.open(source,os.O_RDONLY)
                blob=os.pread(handles[source],length,offset)
                if len(blob)!=length:raise ValueError('truncated source record')
                stream_hash.update(blob);f.write(blob)
    finally:
        for fd in handles.values():os.close(fd)
    if digest(pending)!=stream_hash.hexdigest():raise ValueError('packed byte readback differs')
    pending.rename(dest/'records.bin')
    atomic_json(dest/'verification.json',dict(passed=True,records_checked=len(plan['blocks']),
        method='all source certificate file hashes checked; exact compressed blocks copied; full concatenated SHA256 readback',
        source_certificates=plan['sources'],files={'records.bin':stream_hash.hexdigest(),**{p.name:digest(p) for p in sorted(dest.iterdir()) if p.name!='records.bin'}},
        bytes=sum(p.stat().st_size for p in dest.iterdir())))
    manifest=read(out/'work/manifest-planned.json');manifest['store_verification_sha256']=digest(dest/'verification.json')
    atomic_json(dest.parent/'manifest-v1.json',manifest)
    print(json.dumps(dict(packed_records=len(plan['blocks']),compressed_bytes=(dest/'records.bin').stat().st_size)),flush=True)


def seal_delta(out):
    """File-only v6b release: hash planned payload, write only non-base blocks."""
    from pkatrain.production_graphs import output
    out=Path(out);plan=read(out/'work/copy-blocks.json');dest=output(out/'runtime','pinder')/'store-v2'
    delta=out/'delta';delta.mkdir();base=out/'inputs/base-pinder/store-v2';handles={};blocks=[];position=0;stream=hashlib.sha256()
    for folder,expected in plan['sources'].items():
        p=Path(folder)
        if digest(p/'verification.json')!=expected:raise ValueError('source certificate changed')
        for name,h in read(p/'verification.json')['files'].items():
            if digest(p/name)!=h:raise ValueError(('source file changed',p,name))
    try:
        with (delta/'records.bin').open('xb') as f:
            for name,offset,length in plan['blocks']:
                if name not in handles:handles[name]=os.open(name,os.O_RDONLY)
                blob=os.pread(handles[name],length,offset)
                if len(blob)!=length:raise ValueError('truncated source block')
                stream.update(blob)
                if name==str(base/'records.bin'):blocks.append(['base',offset,length])
                else:blocks.append(['delta',position,length]);f.write(blob);position+=length
    finally:
        for fd in handles.values():os.close(fd)
    atomic_json(delta/'reconstruction.json',dict(blocks=blocks,base_verification_sha256=digest(base/'verification.json'),
        records_sha256=stream.hexdigest(),delta_sha256=digest(delta/'records.bin'),policy='verified source compressed blocks; only delta materialized on Coulson'))
    atomic_json(dest/'verification.json',dict(passed=True,records_checked=len(blocks),
        physical_payload='Reconstruct records.bin using delta/reconstruction.json; no full packed copy made on Coulson',
        method='all source certificate files SHA256 checked; planned concatenation SHA256; original per-record array hashes retained',
        source_certificates=plan['sources'],files={'records.bin':stream.hexdigest(),**{p.name:digest(p) for p in sorted(dest.iterdir())}},
        bytes=sum(b[2] for b in plan['blocks'])+sum(p.stat().st_size for p in dest.iterdir())))
    manifest=read(out/'work/manifest-planned.json');manifest['store_verification_sha256']=digest(dest/'verification.json')
    atomic_json(dest.parent/'manifest-v1.json',manifest)
    print(json.dumps(dict(records=len(blocks),delta_bytes=position,expanded_records_bytes=sum(b[2] for b in plan['blocks']))),flush=True)


def tables(out,workers):
    require_compute(threads=workers);out=Path(out)
    from pkatrain.production_graphs import output
    destination=output(out/'runtime','pinder');records=read(destination/'store-v2/records.json')
    origins={cid:Path(p) for cid,p in read(out/'work/assembly.json')['selected_source'].items()}
    for name in TABLES:merge_table(destination,name,records,origins)
    print(json.dumps(dict(tables=list(TABLES),records=len(records))),flush=True)


def pesto_inputs(out,workers):
    """Two isolated physical partners; antibody input retains H and L together.

    Residue numbers are unique graph-node indices, so the existing PeSTo runner's
    residue-number mapping remains unambiguous across both antibody chains.
    Physical chain IDs are preserved in the PDB and recorded in original_keys.
    """
    require_compute(threads=workers);out=Path(out)
    from biotite.structure.io import pdb
    from jaxpropka.topology import load_topology
    from .fv_labels import read_atoms
    from pkatrain.production_graphs import output
    from pkatrain.production_residue import ResidueTable
    root=out/'runtime' if (output(out/'runtime','pinder')/'store-v2/records.json').exists() else out/'fv-build'
    table=ResidueTable(root);records=[r for r in read(output(root,'pinder')/'store-v2/records.json') if '__fv__' in r['id']]
    dest=out/'pesto';dest.mkdir()
    with zipfile.ZipFile(dest/'pesto-inputs.zip','x',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for row in records:
            cid=row['id'];atoms=read_atoms(out/'fv-build'/FV_REL/'entries'/cid/'AB.cif.gz');keys=load_topology(atoms,gap_policy='cap',freeze_disulfides=True).keys
            sides=table.row(cid)['side'];lookup={(k.chain,k.number,k.insertion):i for i,k in enumerate(keys)}
            heavy=atoms[(atoms.element!='H')&(atoms.element!='D')&~atoms.hetero]
            node=np.asarray([lookup.get((str(c),int(r),str(i).strip()),-1) for c,r,i in zip(heavy.chain_id,heavy.res_id,heavy.ins_code)])
            heavy=heavy[node>=0];node=node[node>=0];heavy.res_id=node+1;heavy.ins_code[:]=''
            for side,name in enumerate(['A','B']):
                sub=heavy[sides[node]==side];f=pdb.PDBFile();f.set_structure(sub);text=io.StringIO();f.write(text)
                # Round-trip input parsing checks each atom's physical chain and node identity.
                check=pdb.PDBFile.read(io.StringIO(text.getvalue())).get_structure(model=1)
                if not np.array_equal(check.chain_id,sub.chain_id) or not np.array_equal(check.res_id,sub.res_id):raise AssertionError(cid)
                z.writestr(f'{cid}/{name}.pdb',text.getvalue())
            info=dict(id=cid,split=row['split'],n=row['n'],chains=['A','B'],code=sides.tolist(),resnum=list(range(1,len(keys)+1)),
                icode=['']*len(keys),missing=int(len(keys)-len(np.unique(node))),
                original_keys=[[k.chain,int(k.number),k.insertion] for k in keys],
                side_definition={'A':['H','L'],'B':['G']},status='GPU inputs only; no PeSTo predictions')
            z.writestr(cid+'/residues.json',json.dumps(info))
    atomic_json(dest/'manifest.json',dict(records=len(records),partner_inputs=2*len(records),GPU_inference_run=False,
        input_sha256=digest(dest/'pesto-inputs.zip'),
        runner='experiments/4_backbone/scripts/pool-v5/run_pesto_gpu.py',
        policy='A contains H+L jointly; B contains G alone. Unique graph-node residue numbers; physical chains preserved.'))
    print(json.dumps(read(dest/'manifest.json')),flush=True)


def verify(out,workers):
    require_compute(threads=workers);out=Path(out);root=out/'runtime'
    from pkatrain import production_graphs as pg,production_loading as pl,production_residue as pr
    from pkatrain.production_sidechains import SidechainTable
    from pkatrain.production_inputs import BackboneTable,ConcatTable
    from pkatrain.production_aux import ContactTable
    from pkatrain.production_gate import DisulfideTable
    from pkatrain.loading import LoaderConfig,BucketPolicy
    manifest=read(pg.output(root,'pinder')/'manifest-v1.json');by={r['id']:r for r in manifest['records']}
    assembly=read(out/'work/assembly.json')
    for origin in sorted(set(assembly['selected_source'].values())):
        p=Path(origin);prior=read(p/'manifest-v1.json')
        if prior['store_verification_sha256']!=digest(p/'store-v2/verification.json'):raise AssertionError(('source weight manifest/store differ',origin))
        prior_rows={r['id']:r for r in prior['records']}
        for cid,source in assembly['selected_source'].items():
            if source==origin and any(by[cid][f]!=prior_rows[cid][f] for f in ['w_burial_mean','w_interface_mean']):raise AssertionError((cid,'weight means changed'))
    table=pr.ResidueTable(root);pool=tsv(out/'pool/pinder.tsv');fv=[r for r in pool if r.get('unit')=='Fv']
    fv_all=fv+[r for r in tsv(out/'pool/pinder-val.tsv') if r.get('unit')=='Fv']
    materialized=(pg.output(root,'pinder')/'store-v2/records.bin').exists()
    stores={}
    def raw(cid):
        path=pg.output(root,'pinder') if materialized else Path(assembly['selected_source'][cid])
        if path not in stores:stores[path]=pg.ProductionStore(path/'store-v2')
        return stores[path].raw(cid)
    for row in fv_all:
        cid=row['id'];r=table.row(cid);s=np.asarray(by[cid]['residue_side']);arrays=raw(cid)
        if int(row['n_res'])!=by[cid]['n']:raise AssertionError((cid,'pool/store residue count'))
        if not np.array_equal(s,r['side']) or len(np.unique(r['chain']))!=3 or len(np.unique(s))!=2:raise AssertionError((cid,'Fv partition'))
        if np.any(s[r['i']]==s[r['j']]):raise AssertionError((cid,'same-side cross pair'))
        expected=arrays['edge_mask'] & (s[:,None]==s[arrays['neighbors']])
        if not np.array_equal(arrays['branch_edge_mask'][1],expected):raise AssertionError((cid,'free residue masks'))
        sr=arrays['site_residue'];expected=arrays['site_edge_mask'] & (s[sr,None]==s[sr[arrays['site_neighbors']]])
        if not np.array_equal(arrays['branch_site_edge_mask'][1],expected):raise AssertionError((cid,'free site masks'))
        if np.any(r['rsa'][:,0]>r['rsa'][:,1]+1e-6):raise AssertionError((cid,'bound RSA exceeds side-free RSA'))
    audit=read(FV/'build/audit.json');kinds={r['id']:r['kind'] for r in audit['unchanged']}
    nb=[r for r in pool if 'nanobody' in kinds.get(r['id'],'').lower()]
    other=[r for r in pool if r['stratum']!='Ab/Ag'];policy=BucketPolicy.from_json(manifest['bucket_policy'])
    old=pr.chain_metadata(V5/'pool/pool-v5/pinder.tsv');new=pr.chain_metadata(out/'pool/pinder.tsv');chosen=None
    recovered=set()
    if read(out/'registration.json')['version']=='pool-v6c':
        recovered={r['id'] for r in read(V6B/'work/no-supervision-causes.json')['entries'] if r['cause'].startswith('noncanonical_sequence')}
    fv_order=sorted(fv,key=lambda r:(r['id'] not in recovered,Path(assembly['selected_source'][r['id']])!=pg.output(out/'fv-new','pinder'))) if not materialized else fv
    for f in fv_order:
        bucket=policy.bucket(by[f['id']]['n'])
        b=next((r for r in nb if policy.bucket(by[r['id']]['n'])==bucket and new[r['id']][0]==pr.STRATA['Ab/Ag'] and pr.chain_guard(new[f['id']],new[r['id']]) is None),None)
        n=next((r for r in other if policy.bucket(by[r['id']]['n'])==bucket),None)
        if b and n and policy.batch_size(bucket)>=3:chosen=[f['id'],b['id'],n['id']];break
    if chosen is None:raise AssertionError('no mixed Fv/nanobody/non-AbAg production bucket')
    load_manifest=manifest
    if not materialized:
        # Honest three-record packed store with the exact release blocks. Use
        # the full release's capacities and normalisation, and real loaders.
        smoke=pg.output(out/'smoke','pinder');smoke.mkdir(parents=True)
        atomic_json(smoke/'ids.json',dict(ids=[[cid,'train'] for cid in chosen]))
        recs={r['id']:r for r in read(pg.output(root,'pinder')/'store-v2/records.json')};records=[recs[cid] for cid in chosen]
        def blobs():
            for r in records:
                p=Path(assembly['selected_source'][r['id']]);store=pg.ProductionStore(p/'store-v2')
                i=store.by_id[r['id']];a,b=map(int,store.offsets[i:i+2]);blob=os.pread(store.fd,b-a,a);store.close();yield blob
        pg._write_store(smoke,'pinder',records,read(pg.output(root,'pinder')/'store-v2/metadata.json')['dtypes'],blobs(),{},workers)
        load_manifest=dict(manifest,store=str(smoke/'store-v2'),store_verification_sha256=digest(smoke/'store-v2/verification.json'),records=[by[cid] for cid in chosen])
        atomic_json(smoke/'manifest-v1.json',load_manifest)
    source=pl.AuxPinderSource(load_manifest,ContactTable(root),config=LoaderConfig(workers=min(workers,4)),norms=pl.normalization(manifest),
        sidechains=ConcatTable(SidechainTable(root,'pinder'),BackboneTable(root,'pinder')),spread=True)
    source.residues=table;source.sample_edges=True;source.decoy_retype=True;source.within_sample=True;source.quartet_count=16
    source.disulfides=DisulfideTable(root,'pinder');source.drop_bonded_cys=True
    batch=source.load(chosen);source.close();graph=batch[0]
    if int(batch[-1].sum())!=3:raise AssertionError('mixed batch validity')
    for i,cid in enumerate(chosen):
        n=by[cid]['n'];s=graph['residue_side'][i,0,:n];r=table.row(cid)
        if not np.array_equal(s,r['side']):raise AssertionError((cid,'side table disagrees'))
        if np.any(s[r['i']]==s[r['j']]):raise AssertionError((cid,'same-side contact'))
        neighbors=graph['neighbors'][i,1];m=graph['edge_mask'][i,1]
        padded=graph['residue_side'][i,1]
        if np.any(m & (padded[:,None]!=padded[neighbors])):raise AssertionError((cid,'cross-side free edge'))
    if len(set(table.row(chosen[0])['chain']))!=3 or len(set(table.row(chosen[0])['side']))!=2:raise AssertionError('whole Fv partition')
    roles,quartets=pr.chain_quartet_batch(chosen,len(batch[-1]),new,16,np.random.default_rng(0))
    if roles[0]!=0 or not quartets[:,3].any():raise AssertionError('whole-Fv chain quartet eligibility')
    version=read(out/'registration.json')['version'].removeprefix('pool-')
    counts=dict(v5=sum(m[0]==pr.STRATA['Ab/Ag'] and m[1]>=0 for m in old.values()))
    counts[version]=sum(m[0]==pr.STRATA['Ab/Ag'] and m[1]>=0 for m in new.values())
    counts[version+'_Fv']=sum(new[r['id']][0]==pr.STRATA['Ab/Ag'] and new[r['id']][1]==0 for r in fv)
    for name,path in comparison_releases(out):counts[name]=read(path/'loader-smoke.json')['chain_quartet_eligible'][name]
    fractions={}
    for fraction in [.1,.5,.75,1.]:
        fractions[str(fraction)]={name:sum(meta[r['id']][0]==pr.STRATA['Ab/Ag'] and meta[r['id']][1]>=0 and float(r['min_fraction'])<=fraction+1e-12 for r in rows)
            for name,meta,rows in [('v5',old,tsv(V5/'pool/pool-v5/pinder.tsv')),(version,new,pool)]}
        for name,path in comparison_releases(out):fractions[str(fraction)][name]=read(path/'loader-smoke.json')['chain_quartet_eligible_by_fraction'][str(fraction)][name]
    pins=read(out/'registration.json')['input_pins'];changed=[p for p,h in pins.items() if digest(p)!=h]
    if changed:raise AssertionError(('original inputs changed',changed))
    for name in ['pkpdb.tsv','pkpdb-val.tsv','pkpdb-chain-clusters.tsv']:
        if (out/'pool'/name).exists() and digest(out/'pool'/name)!=digest(RUNTIME/'training/pool-v4'/name):raise AssertionError(('pKPDB table changed',name))
    for name in ['pinder.tsv','pinder-val.tsv']:
        prior={r['id']:r for r in tsv(V5/'pool/pool-v5'/name)}
        for row in tsv(out/'pool'/name):
            if row.get('unit')!='Fv' and any(row[k]!=v for k,v in prior[row['id']].items()):raise AssertionError(('legacy pool row changed',row['id']))
    comparisons={}
    for name,path in ([('v6',V6),('v6b',V6B)] if version=='v6c' else [('v6',V6)] if version=='v6b' else []):
        inventory=read(out/'work'/(name+'-readonly-inventory.json'))
        current={str(p.relative_to(path)):[p.stat().st_size,p.stat().st_mtime_ns] for p in path.rglob('*') if p.is_file()}
        if current!=inventory:raise AssertionError(name+' comparison release changed')
        comparisons[name]=True
    for store in stores.values():store.close()
    smoke=dict(passed=True,ids=chosen,kinds=['Fv','nanobody','non-Ab/Ag'],valid=int(batch[-1].sum()),
        padded_batch_size=int(len(batch[-1])),node_shape=list(graph['nodes'].shape),side_shape=list(graph['residue_side'].shape),
        residue_pairs=True,within=True,decoy=True,residue_quartets=16,hotspot='pending GPU PeSTo; not used in this smoke',
        all_Fv_masks_RSA_and_cross_pairs_checked=len(fv_all),
        chain_quartets_drawn=int(quartets[:,3].sum()),drop_bonded_cys=True,
        chain_quartet_eligible_by_fraction=fractions,
        store_smoke='full materialized store' if materialized else 'three exact release records, real packed store and production loader; full release reconstruction checksum separately certified',
        comparison_releases_unchanged=comparisons,
        v6_comparison_release_unchanged=comparisons.get('v6',False),
        chain_quartet_eligible=counts,original_input_pins_checked=len(pins),original_inputs_unchanged=True)
    atomic_json(out/'loader-smoke.json',smoke)
    print(json.dumps(smoke),flush=True)


def install(out,base_runtime):
    """Rebase a NEW extracted release and link unchanged datasets read-only.

    This is file preparation, not a store build or training invocation. Never
    updates the existing runtime; refuses a second installation in this target.
    """
    from pkatrain.production_graphs import output
    out=Path(out).resolve();root=out/'runtime';base=Path(base_runtime).resolve()
    receipt=out/'installed.json'
    if receipt.exists():raise FileExistsError(receipt)
    for name in ['pkpdb','benchmark-val']:
        if not (output(base,name)/'manifest-v1.json').exists():raise FileNotFoundError(output(base,name))
    recipe=read(out/'delta/reconstruction.json');base_store=output(base,'pinder')/'store-v2'
    if digest(base_store/'verification.json')!=recipe['base_verification_sha256']:raise ValueError('base PINDER store differs; do not reconstruct')
    if digest(out/'delta/records.bin')!=recipe['delta_sha256']:raise ValueError('delta records differ')
    destination=output(root,'pinder')/'store-v2/records.bin'
    if destination.exists():raise FileExistsError(destination)
    inputs={k:os.open(p,os.O_RDONLY) for k,p in [('base',base_store/'records.bin'),('delta',out/'delta/records.bin')]}
    pending=destination.with_suffix('.pending')
    try:
        with pending.open('xb') as f:
            for kind,offset,length in recipe['blocks']:
                blob=os.pread(inputs[kind],length,offset)
                if len(blob)!=length:raise ValueError('truncated compressed block')
                f.write(blob)
        if digest(pending)!=recipe['records_sha256']:raise ValueError('reconstructed store hash differs')
        pending.rename(destination)
    finally:
        for fd in inputs.values():os.close(fd)
    path=output(root,'pinder')/'manifest-v1.json';manifest=read(path)
    manifest.update(store=str(output(root,'pinder')/'store-v2'),pool=str(root/'training/pool-v4/pinder.tsv'))
    # Preserve the shipped manifest, with its original provenance, as evidence.
    shutil.copy2(path,path.with_name('manifest-coulson.json'));atomic_json(path,manifest)
    for name in ['pkpdb','benchmark-val']:
        source=output(base,name)
        (output(root,'pinder').parent/name).symlink_to(source,target_is_directory=True)
    atomic_json(receipt,dict(runtime=str(root),base_runtime=str(base),pinder_manifest_sha256=digest(path),
        unchanged_datasets=['pkpdb','benchmark-val'],GPU_inference_run=False,training_run=False))
    print(json.dumps(read(receipt)),flush=True)


def package(out,workers):
    require_compute(threads=workers);out=Path(out)
    if not read(out/'loader-smoke.json')['passed']:raise ValueError('loader smoke required')
    root=out/'runtime';transfer=out/'transfer';data=[p for p in root.rglob('*') if p.is_file()]
    manifest=read(pool_manifest(out));smoke=read(out/'loader-smoke.json')
    edition=manifest['version'].removeprefix('pool-');release='abdata-'+edition
    screen=read(out/'work/screen.json');curation=ready_curated(out)
    payload_missing=not (root/'training/gqt-production-v2/pinder/store-v2/records.bin').exists()
    expected_payload=read(root/'training/gqt-production-v2/pinder/store-v2/metadata.json')['compressed_bytes']
    checked=[r for r in screen['entries'] if not r.get('quarantined')]
    rule_counts={k:sum(any(predicate(c) for c in r.get('rule_components',{}).values()) for r in checked)
        for k,predicate in [('a_heavy',lambda c:c['heavy']),('b_paired',lambda c:bool(c['paired'])),('c_exact_either_chain',lambda c:c['exact_H'] or c['exact_L'])]} if edition in ['v6b','v6c'] else None
    atomic_json(out/'release.json',dict(version=release,passed=True,counts=manifest['counts'],Fv_kept=curation['kept'],
        pkpdb_unchanged={s:dict(Counter(r['stratum'] for r in tsv(out/'pool'/n))) for s,n in [('train','pkpdb.tsv'),('val','pkpdb-val.tsv')]},
        Fv_CDR_screen= {k:v for k,v in screen.items() if k!='entries'},
        Fv_leak_rule_unique_counts=rule_counts,
        Fv_no_supervision_causes={k:v for k,v in read(out/'work/no-supervision-causes.json').items() if k!='entries'} if (out/'work/no-supervision-causes.json').exists() else None,
        inventory_bug_recovery=read(out/'work/recovery.json') if (out/'work/recovery.json').exists() else None,
        Fv_no_supervision=sum(not r['eligible'] and 'topology_error' not in r and 'capacity_error' not in r for r in curation['entries']),
        Fv_capacity_drops=curation.get('capacity_drops',{}),
        Fv_topology_drops=curation['topology_drops'],chain_quartet=smoke['chain_quartet_eligible'],
        chain_quartet_by_fraction=smoke['chain_quartet_eligible_by_fraction'],
        legacy_reuse=read(out/'work/assembly.json')['legacy_records_byte_identical'],
        runtime_files=len(data)+int(payload_missing),runtime_bytes=sum(p.stat().st_size for p in data)+(expected_payload if payload_missing else 0),
        runtime_files_present=len(data),runtime_bytes_present=sum(p.stat().st_size for p in data),
        payload_materialized_on_coulson=not payload_missing,
        runtime_directories=sum(p.is_dir() for p in root.rglob('*'))+1,
        pesto_inputs=read(out/'pesto/manifest.json'),GPU_inference_run=False,training_run=False,
        quarantine_policy=manifest['quarantine_policy'],original_input_pins_checked=smoke['original_input_pins_checked'],original_inputs_unchanged=True))
    # Code is frozen separately: the user requested uncommitted, reviewable work.
    code=[]
    for folder in ['src','benchmarks','tests']:
        code.extend(p for p in (REPO/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix in ('.py','.json','.npz','.yaml','.yml'))
    code.extend([REPO/'pyproject.toml',REPO/'experiments/4_backbone/10_abag_fv_units.md',
        REPO/'experiments/4_backbone/scripts/pool-v5/pool_v5.py',
        REPO/'experiments/4_backbone/scripts/pool-v5/run_pesto_gpu.py',REPO/'_HPC/submission/abag-fv-step4.sbatch'])
    with tarfile.open(transfer/('code-'+edition+'.tar.gz'),'x:gz',compresslevel=1) as archive:
        for p in sorted(set(code)):archive.add(p,arcname=str(p.relative_to(REPO)),recursive=False)
    pinned={str(p.relative_to(REPO)):digest(p) for p in sorted(set(code))}
    atomic_json(out/'code-pins.json',pinned)
    reports=['registration.json','code-pins.json','release.json','loader-smoke.json','pesto/manifest.json',
        'work/screen.json','work/screen-code.py','work/curation-ready.json','work/assembly.json']
    reports += [p for p in ['work/provenance-finalized.json','work/pre-finalization-receipts.tar.gz','work/preflight-source-receipts.tar.gz'] if (out/p).exists()]
    reports += [p for p in ['work/reference-pairs.json','work/no-supervision-causes.json','work/v6-readonly-inventory.json','work/curation-ready-capacity.json','work/pre-capacity-source-receipts.tar.gz'] if (out/p).exists()]
    reports += [p for p in ['work/selection-audit.json','work/recovery.json','work/reuse-fv-records.json','work/v6b-readonly-inventory.json'] if (out/p).exists()]
    # Reuse immutable base blocks on Isambard instead of sending them twice.
    from pkatrain.production_graphs import ProductionStore,output
    delta=out/'delta'
    if not (delta/'reconstruction.json').exists():
        assembly=read(out/'work/assembly.json');base=out/'inputs/base-pinder';base_store=ProductionStore(base/'store-v2')
        full=ProductionStore(output(root,'pinder')/'store-v2');delta=out/'delta';delta.mkdir();blocks=[];position=0
        with (delta/'records.bin').open('xb') as f:
            for cid in full.ids:
                if assembly['selected_source'][cid]==str(base):
                    i=base_store.by_id[cid];a,b=map(int,base_store.offsets[i:i+2]);blocks.append(['base',a,b-a])
                else:
                    i=full.by_id[cid];a,b=map(int,full.offsets[i:i+2]);blob=os.pread(full.fd,b-a,a);f.write(blob)
                    blocks.append(['delta',position,len(blob)]);position+=len(blob)
        base_store.close();full.close()
        atomic_json(delta/'reconstruction.json',dict(blocks=blocks,base_verification_sha256=digest(base/'store-v2/verification.json'),
            records_sha256=read(output(root,'pinder')/'store-v2/verification.json')['files']['records.bin'],
            delta_sha256=digest(delta/'records.bin'),policy='copy compressed blocks; no graph rebuild or re-encoding'))
    files=[p for p in data if p!=output(root,'pinder')/'store-v2/records.bin']+list((out/'pool').iterdir())+[out/p for p in reports]+list(delta.iterdir())
    import zstandard
    with (transfer/('training-'+edition+'.tar.zst')).open('xb') as f:
        with zstandard.ZstdCompressor(level=1,threads=min(workers,8)).stream_writer(f,closefd=False) as compressed:
            with tarfile.open(fileobj=compressed,mode='w|') as archive:
                for p in sorted(files):archive.add(p,arcname=str(p.relative_to(out)),recursive=False)
    shutil.copy2(out/'pesto/pesto-inputs.zip',transfer/'pesto-inputs.zip')
    instructions='''# abdata-v6: installation on Isambard\n\nTransfer exactly the five files listed in SHA256SUMS plus SHA256SUMS itself (six files).\nVerify `sha256sum -c SHA256SUMS` before extracting. All destinations must be NEW.\n\n1. Extract training-v6.tar.zst into /scratch/u6xq/hussain.u6xq/_runtime/abdata-v6.\n2. Extract code-v6.tar.gz into a NEW node-local code-v6 directory (keep the archive on scratch).\n3. Put pesto-inputs.zip in that release's pesto/ directory.\n4. With PYTHONPATH pointing to that node-local code-v6/src, run:\n\n   python -m pkabench.fv_pool install --out /scratch/u6xq/hussain.u6xq/_runtime/abdata-v6 --base-runtime /scratch/u6xq/hussain.u6xq/_runtime/jax-Ka/pkabench\n\n5. Use PKABENCH_RUNTIME=<release>/runtime for training. The historical pool-v4 path inside this runtime contains pool-v6. Clear old PKATRAIN_PINDER_STORE overrides and omit the v5 --pinder-extra/--pinder-manifest flags: this is already the full v6 store.\n\nOnly unchanged pKPDB and benchmark-val production folders are linked from the existing runtime. The existing base PINDER store-v2 is required: install reconstructs records.bin from its unchanged compressed blocks and the new delta, then checks the published SHA256. No graph rebuild or re-encoding occurs. Existing environments/checkpoints remain dependencies. No old PINDER entries, RCSB downloads, base-store input copy, or failed build attempts need transferring.\n\nPeSTo is NOT run. The zip has 204 partner inputs for 102 Fvs: A = H+L jointly, B = antigen. Physical chains are retained; unique graph-node residue numbers avoid H/L mapping collisions. The existing pool-v5/run_pesto_gpu.py in code-v6 accepts this format. Its model/checkpoint is an existing Isambard dependency. After GPU inference, pack/verify its scores using side.npy as the oracle side codes, and join them with the unchanged legacy PeSTo oracle before enabling hotspot masking; no placeholder predictions are supplied.\n'''
    instructions=instructions.replace('abdata-v6',release).replace('code-v6','code-'+edition).replace('training-v6','training-'+edition).replace('pool-v6',manifest['version'])
    instructions=instructions.replace('204 partner inputs for 102 Fvs',str(2*curation['kept'])+' partner inputs for '+str(curation['kept'])+' Fvs')
    # Five payloads: archive, code, PeSTo inputs, instructions, inventory; checksums is file six.
    (transfer/'INSTALL.md').write_text(instructions)
    inventory={p.name:dict(bytes=p.stat().st_size,sha256=digest(p)) for p in sorted(transfer.iterdir())}
    atomic_json(transfer/'inventory.json',dict(files=inventory,training_runtime=read(out/'release.json'),
        transfer_file_count=6,transfer_directory_count=1))
    (transfer/'SHA256SUMS').write_text(''.join(digest(p)+'  '+p.name+'\n' for p in sorted(transfer.iterdir())))
    print(json.dumps(dict(transfer_files=6,transfer_bytes=sum(p.stat().st_size for p in transfer.iterdir()),
        runtime_files=len(data),runtime_bytes=sum(p.stat().st_size for p in data))),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase');p.add_argument('--out',required=True);p.add_argument('--workers',type=int,default=8)
    p.add_argument('--base-runtime')
    a=p.parse_args()
    if a.phase=='register':registration(a.out)
    elif a.phase=='register-v6c':register_v6c(a.out,a.workers)
    elif a.phase=='audit-v6c':audit_v6c(a.out,a.workers)
    elif a.phase=='register-v6b':register_v6b(a.out,a.workers)
    elif a.phase=='screen-v6b':screen_v6b(a.out,a.workers)
    elif a.phase=='curate-v6b':curate_v6b(a.out,a.workers)
    elif a.phase=='curate-v6c':curate_v6c(a.out,a.workers)
    elif a.phase=='recovery':recovery_report(a.out,a.workers)
    elif a.phase=='build-new':build_new_fvs(a.out,a.workers)
    elif a.phase=='number':number(a.out,a.workers)
    elif a.phase=='screen':screen(a.out,a.workers)
    elif a.phase=='curate':curate(a.out,a.workers)
    elif a.phase=='pool':prepare_pool(a.out,a.workers)
    elif a.phase=='build':build_fv(a.out,a.workers)
    elif a.phase=='assemble':assemble(a.out,a.workers)
    elif a.phase=='copy-payload':copy_payload(a.out)
    elif a.phase=='seal-delta':seal_delta(a.out)
    elif a.phase=='tables':tables(a.out,a.workers)
    elif a.phase=='finalize-provenance':finalize_provenance(a.out,a.workers)
    elif a.phase=='preflight':preflight(a.out,a.workers)
    elif a.phase=='capacity':capacity_check(a.out,a.workers)
    elif a.phase=='pesto-inputs':pesto_inputs(a.out,a.workers)
    elif a.phase=='verify':verify(a.out,a.workers)
    elif a.phase=='package':package(a.out,a.workers)
    elif a.phase=='install':install(a.out,a.base_runtime)
    else:raise ValueError(a.phase)


if __name__=='__main__':main()
