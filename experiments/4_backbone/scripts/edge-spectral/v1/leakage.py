"""Offline checkpoint-list and sequence overlap audit; missing references explicit."""
import argparse,csv,gzip,hashlib,json,os,pickle,re,subprocess
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from pkabench.runtime import atomic_json,require_compute,digest

BASE=Path('/home/coulson/oc/lina4225/_runtime')
RUNTIME=BASE/'jax-Ka/pkabench';ANM=BASE/'jax-Ka/anm-pilot-v1'
GIT=ANM/'masif-audit-v1/udocker/containers/173f10be-8d47-37f2-b2f9-f938b633dc14/ROOT/masif/.git'
COMMIT='05d15e6bdcee6dc8eff0047735c2db59edcf70fc'

def key(s):return 's'+hashlib.sha256(s.encode()).hexdigest()[:20]
def read(p):return json.loads(Path(p).read_text())
def fasta(path,seqs):path.write_text(''.join('>'+k+'\n'+s+'\n' for k,s in sorted(seqs.items())))

def raw_sequences(task):
    import gemmi
    pdb,path,chains=task
    if path is None:return dict(pdb=pdb,missing_pdb=True,sequences={},missing_chains=sorted(chains))
    try:
        block=gemmi.cif.read(path).sole_block();entities={};mapping={}
        for row in block.find('_entity_poly.',['entity_id','type','pdbx_seq_one_letter_code_can','pdbx_strand_id']):
            eid,kind,seq,authors=[gemmi.cif.as_string(x) for x in row]
            if kind.lower()!='polypeptide(l)':continue
            sequence=''.join(re.sub(r'\([^)]*\)','X',seq).split()).upper();entities[eid]=sequence
            for chain in authors.split(','):mapping[chain.strip()]=eid
        # atom-site association handles files without pdbx_strand_id metadata.
        if not mapping:
            for row in block.find('_atom_site.',['auth_asym_id','label_entity_id']):
                chain,eid=map(gemmi.cif.as_string,row)
                if eid in entities:mapping[chain]=eid
        seqs={c:entities[mapping[c]] for c in chains if c in mapping}
        return dict(pdb=pdb,path=path,sequences=seqs,missing_chains=sorted(set(chains)-set(seqs)))
    except Exception as e:return dict(pdb=pdb,path=path,sequences={},missing_chains=sorted(chains),error=repr(e))

def prepare(out,workers,reference_split='train'):
    out=Path(out);reference={};provenance={}
    for split,name in [('train','training'),('test','testing')]:
        relative='data/masif_ppi_search/lists/'+name+'.txt'
        path=out/('masif-'+name+'.txt')
        if path.exists():
            data=path.read_bytes()
            if hashlib.sha256(data).hexdigest()!=read(out/'list-evidence.json')[name]['sha256']:raise ValueError('checkpoint-linked list changed')
        else:
            data=subprocess.check_output(['git','--git-dir='+str(GIT),'show',COMMIT+':'+relative]);path.write_bytes(data)
        rows=[x.strip() for x in data.decode().splitlines() if x.strip() and not x.startswith('#')]
        reference[split]=rows;provenance[split]=dict(commit=COMMIT,path=relative,sha256=hashlib.sha256(data).hexdigest(),entries=len(rows),pdbs=len({x[:4].lower() for x in rows}),
            container_working_copy_identical=data==(GIT.parent/relative).read_bytes())
    wanted=defaultdict(set)
    for line in reference[reference_split]:
        parts=line.split('_');wanted[parts[0].lower()].update(''.join(parts[1:3]))
    raw={p.stem.split('.')[0].lower():str(p) for p in (RUNTIME/'pretraining/pkpdb-v1/structures').glob('*/*.cif.gz')}
    raw.update({p.name[:4].lower():str(p) for p in (RUNTIME/'pretraining/pinder-pkai-fv-v1/rcsb').glob('*.cif.gz')})
    with ProcessPoolExecutor(workers) as pool:refs=list(pool.map(raw_sequences,[(pdb,raw.get(pdb),chains) for pdb,chains in sorted(wanted.items())]))
    with (BASE/'abdata-v6c/pool/pinder-val.tsv').open() as f:val=list(csv.DictReader(f,delimiter='\t'))
    queries=[]
    for row in val:
        cid=row['id'];folder=BASE/'abdata-v6c/fv-build/pretraining/pinder-pkai-fv-v1/labels-v3/entries'/cid if row.get('unit')=='Fv' else RUNTIME/'pretraining/pinder-pkai-v1/entries'/cid
        with gzip.open(folder/'input_atom_mask.json.gz','rt') as f:seqs=json.load(f)['sequences']
        queries.append(dict(id=cid,stratum=row['stratum'],Fv=row.get('unit')=='Fv',sequences=seqs,
            pdb_train=cid[:4].lower() in {x[:4].lower() for x in reference['train']},
            pdb_test=cid[:4].lower() in {x[:4].lower() for x in reference['test']}))
    allseqs={key(s):s for r in refs for s in r['sequences'].values()}
    qseqs={key(r['sequence']):r['sequence'] for q in queries for r in q['sequences']}
    fasta(out/'masif-reference.fasta',allseqs);fasta(out/'validation-chains.fasta',qseqs)
    cached={}
    for p in [BASE/'abdata-v5/pool/anarci.json',BASE/'abdata-v6c/work/numbered.json']:
        cached.update(read(p)['numbered'])
    seqs={**allseqs,**qseqs};todo={k:s for k,s in seqs.items() if k not in cached}
    atomic_json(out/'numbered-cached.json',dict(numbered={k:cached[k] for k in seqs if k in cached}))
    atomic_json(out/'numbering-todo.json',todo)
    atomic_json(out/'leakage-inputs.json',dict(provenance=provenance,reference_split=reference_split,reference_complexes=reference,reference_structures=refs,queries=queries,
        reference_sequence_keys=sorted(allseqs),query_sequence_keys=sorted(qseqs),sequences=seqs,
        missing_reference_pdbs=[r['pdb'] for r in refs if r.get('missing_pdb')],
        missing_reference_chains={r['pdb']:r['missing_chains'] for r in refs if r['missing_chains']},
        source_checkpoint_provenance=read(ANM/'masif-checkpoint-fix-v1/paper-original/provenance.json')))
    print(json.dumps(dict(reference_pdbs=len(refs),missing_pdbs=sum(r.get('missing_pdb',False) for r in refs),missing_chain_pdbs=sum(bool(r['missing_chains']) for r in refs),reference_sequences=len(allseqs),queries=len(qseqs),numbering_todo=len(todo),provenance=provenance)),flush=True)

def number(out,workers):
    from masif_pkpdb_abag import number_chunk
    out=Path(out);todo=sorted(read(out/'numbering-todo.json').items());raw=read(out/'numbered-cached.json')['numbered']
    chunks=[todo[i:i+32] for i in range(0,len(todo),32)]
    from functools import partial
    with ProcessPoolExecutor(workers) as pool:
        for i,result in enumerate(pool.map(partial(number_chunk,details=True),chunks)):
            raw.update(result)
            if i%20==0:print(json.dumps(dict(numbered_chunks=i+1,total=len(chunks))),flush=True)
    atomic_json(out/'numbered.json',dict(numbered=raw))

def extend(out,workers):
    """Fill missing reference chains from the existing pool prefilter inventory.

    Only original copy-1 author chain IDs with a unique sequence are accepted;
    ambiguous variants stay unresolved. No coordinates or external data fetched.
    """
    out=Path(out);data=read(out/'leakage-inputs.json');source=BASE/'abdata-v5/pool/state.pkl'
    with source.open('rb') as f:state=pickle.load(f)  # trusted locally generated pool snapshot
    missing={r['pdb']:set(r['missing_chains']) for r in data['reference_structures'] if r['missing_chains']};lookup=defaultdict(set)
    for row in state['candidates']['pinder'][0]:
        cid=row['id'];pdb=cid[:4].lower()
        if pdb not in missing or '_rl' not in row:continue
        for part,seq in zip(cid.split('--'),row['_rl']):
            label=part.split('__')[1].rsplit('_',1)[0];match=re.match(r'^(.*?)(\d+)$',label)
            if match and match.group(2)=='1' and match.group(1) in missing[pdb]:lookup[pdb,match.group(1)].add(seq)
    added=[];ambiguous=[]
    for row in data['reference_structures']:
        for chain in list(row['missing_chains']):
            seqs=lookup[row['pdb'],chain]
            if len(seqs)==1:
                seq=next(iter(seqs));row['sequences'][chain]=seq;row['missing_chains'].remove(chain)
                added.append(dict(pdb=row['pdb'],chain=chain,key=key(seq),source='pool-v5 prefilter holoR/holoL unique copy-1 sequence'))
            elif len(seqs)>1:ambiguous.append(dict(pdb=row['pdb'],chain=chain,variants=len(seqs)))
    allseqs={key(s):s for r in data['reference_structures'] for s in r['sequences'].values()}
    qseqs={key(r['sequence']):r['sequence'] for q in data['queries'] for r in q['sequences']};seqs={**allseqs,**qseqs}
    data.update(reference_sequence_keys=sorted(allseqs),sequences=seqs,
        coordinate_missing_reference_pdbs=data['missing_reference_pdbs'],
        missing_reference_pdbs=[r['pdb'] for r in data['reference_structures'] if not r['sequences']],
        missing_reference_chains={r['pdb']:r['missing_chains'] for r in data['reference_structures'] if r['missing_chains']},
        reference_extension=dict(source=str(source),sha256=digest(source),added=added,ambiguous=ambiguous))
    if (out/'leakage.json').exists():(out/'leakage-initial.json').write_bytes((out/'leakage.json').read_bytes())
    atomic_json(out/'leakage-inputs.json',data);fasta(out/'masif-reference.fasta',allseqs)
    raw=read(out/'numbered.json')['numbered'];atomic_json(out/'numbered-cached.json',dict(numbered=raw))
    atomic_json(out/'numbering-todo.json',{k:s for k,s in seqs.items() if k not in raw})
    print(json.dumps(dict(added_chains=len(added),ambiguous_chains=len(ambiguous),remaining_missing_pdbs=len(data['missing_reference_pdbs']),remaining_missing_chain_pdbs=len(data['missing_reference_chains']),new_numbering=sum(k not in raw for k in seqs))),flush=True)

def mmseqs(out,workers):
    out=Path(out);exe=RUNTIME/'audits/foldbench-full-v1/tools/mmseqs/bin/mmseqs'
    def run(q,t,name):
        suffix=hashlib.sha256((digest(q)+digest(t)).encode()).hexdigest()[:12]
        cmd=[str(exe),'easy-search',str(q),str(t),str(out/(name+'.tsv')),str(out/(name+'-tmp-'+suffix)),
             '--min-seq-id','0.7','-c','0.8','--cov-mode','0','--threads',str(workers),'-s','7.5','--max-seqs','100000',
             '--format-output','query,target,fident,qcov,tcov']
        with (out/(name+'.log')).open('w') as log:subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
    run(out/'validation-chains.fasta',out/'masif-reference.fasta','whole-chain')
    numbered=read(out/'numbered.json')['numbered'];inputs=read(out/'leakage-inputs.json')
    def cdr(keys):
        result={}
        for k in keys:
            for i,d in enumerate(numbered.get(k,[])):
                if d['chain_type']=='H':
                    s=''.join(r[2] for c in ['cdr1','cdr2','cdr3'] for r in d[c])
                    if s:result[k+'_'+str(i)]=s
        return result
    fasta(out/'query-h-cdr.fasta',cdr(inputs['query_sequence_keys']));fasta(out/'reference-h-cdr.fasta',cdr(inputs['reference_sequence_keys']))
    run(out/'query-h-cdr.fasta',out/'reference-h-cdr.fasta','heavy-concat-cdr')

def evaluate(out,workers):
    from pkabench.fv_pool import v5_helpers,cdr_hits
    out=Path(out);data=read(out/'leakage-inputs.json');helper=v5_helpers();numbered=helper.load_anarci(out/'numbered.json');raw=read(out/'numbered.json')['numbered']
    refseq={data['sequences'][k] for k in data['reference_sequence_keys']};refkeys=set(data['reference_sequence_keys'])
    by_type={kind:{k:[d for d in domains if d['type']==kind] for k,domains in numbered.items()} for kind in ['H','L']}
    def hits(name):
        result=defaultdict(list)
        with (out/(name+'.tsv')).open() as f:
            for q,t,ident,qcov,tcov in csv.reader(f,delimiter='\t'):
                if float(ident)>=.7-1e-12 and min(float(qcov),float(tcov))>=.8-1e-12:result[q].append(t)
        return result
    whole=hits('whole-chain');hconcat=hits('heavy-concat-cdr');rows=[];cache={}
    refs_by_pdb={r['pdb']:r['sequences'] for r in data['reference_structures']};pairs=[]
    def types(k):return {d['chain_type'] for d in raw.get(k,[])}
    reference_split=data.get('reference_split','train')
    for line in data['reference_complexes'][reference_split]:
        pdb,*partners=line.split('_');seqs=refs_by_pdb.get(pdb.lower(),{})
        for partner in partners[:2]:
            h={key(seqs[c]) for c in partner if c in seqs and 'H' in types(key(seqs[c]))}
            l={key(seqs[c]) for c in partner if c in seqs and types(key(seqs[c]))&{'K','L'}}
            if len(h)==len(l)==1:pairs.append(dict(id=line+':'+partner,H=next(iter(h)),L=next(iter(l))))
    for row in data['queries']:
        reasons=[];heavy={};light={};exact=[];nonab=[]
        for chain in row['sequences']:
            s=chain['sequence'];k=key(s);kind=types(k)
            if row['stratum']=='Ab/Ag' and kind:
                if k in refkeys:exact.append(dict(chain=chain['chain'],reference=k))
                if 'H' in kind:
                    if (k,'H') not in cache:cache[k,'H']=cdr_hits(s,refseq,by_type['H'],helper)
                    heavy.update(cache[k,'H'])
                    for domain,d in enumerate(raw.get(k,[])):
                        if d['chain_type']=='H':heavy.update({r.rsplit('_',1)[0]:dict(concat_cdr=True) for r in hconcat.get(k+'_'+str(domain),[])})
                if kind&{'K','L'}:
                    if (k,'L') not in cache:cache[k,'L']=cdr_hits(s,refseq,by_type['L'],helper)
                    light.update(cache[k,'L'])
            elif whole.get(k):nonab.append(dict(chain=chain['chain'],references=whole[k]))
        paired=[p for p in pairs if p['H'] in heavy and p['L'] in light]
        if row['pdb_train'] and reference_split=='train':reasons.append('training_PDB')
        if row['pdb_test'] and reference_split=='test':reasons.append('testing_PDB')
        if nonab:reasons.append('non_antibody_whole_chain_70_80')
        if heavy:reasons.append('heavy_CDR')
        if paired:reasons.append('paired_HL_same_reference')
        if exact:reasons.append('exact_antibody_chain')
        rows.append(dict(id=row['id'],stratum=row['stratum'],Fv=row['Fv'],pdb_train=row['pdb_train'],pdb_test=row['pdb_test'],affected=bool(reasons),
            reasons=reasons,non_antibody=nonab,heavy_hits=sorted(heavy),paired_hits=paired,exact=exact))
    atomic_json(out/'leakage.json',dict(records=rows,sequence_reference_split=reference_split,training_reference_provenance=data['provenance']['train'],testing_reference_provenance=data['provenance']['test'],
        train_pdb_overlap=sum(r['pdb_train'] for r in rows),test_pdb_overlap=sum(r['pdb_test'] for r in rows),affected=sum(r['affected'] for r in rows),
        paired_references=len(pairs),missing_reference_pdbs=data['missing_reference_pdbs'],missing_reference_chains=data['missing_reference_chains'],
        sequence_audit_complete=not data['missing_reference_chains'],policy='v6c H-or-paired-or-exact; 70% identity / 80% bidirectional coverage for non-antibody chains; light similarity alone permitted',
        caveat='Unflagged means no detected overlap against locally available references; missing references are not certified clean.'))
    print(json.dumps({k:v for k,v in read(out/'leakage.json').items() if k not in ['records','missing_reference_pdbs','missing_reference_chains']}),flush=True)

def combine(out,workers):
    """Conservatively exclude overlap with either author list, retaining causes.

    Training overlap is model-exposure leakage; author-test overlap is reported
    separately and excluded too, without claiming it was checkpoint training.
    """
    out=Path(out);original=out/'training-leakage.json'
    if not original.exists():original.write_bytes((out/'leakage.json').read_bytes())
    train=read(original);test_path=out/'test-reference/leakage.json';test=read(test_path)
    assert train.get('sequence_reference_split','train')=='train' and test['sequence_reference_split']=='test'
    by_id={r['id']:r for r in test['records']};assert set(by_id)=={r['id'] for r in train['records']}
    rows=[]
    for row in train['records']:
        other=by_id[row['id']];reasons=row['reasons']+['test_reference/'+x for x in other['reasons']]
        rows.append(dict(row,reasons=reasons,affected=bool(reasons),training_affected=row['affected'],testing_affected=other['affected']))
    combined=dict(train,records=rows,sequence_reference_split='train_and_test',training_affected=train['affected'],
        testing_affected=test['affected'],affected=sum(r['affected'] for r in rows),
        sequence_audit_complete=train['sequence_audit_complete'] and test['sequence_audit_complete'],
        test_reference=dict(path=str(test_path),sha256=digest(test_path),
            missing_reference_pdbs=len(test['missing_reference_pdbs']),missing_reference_chain_pdbs=len(test['missing_reference_chains'])),
        exclusion_policy='Union of detected training-list and author-test-list overlap; test overlap is not called checkpoint training leakage')
    atomic_json(out/'leakage.json',combined)
    print(json.dumps({k:combined[k] for k in ['training_affected','testing_affected','affected','exclusion_policy']}),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','extend','number','mmseqs','evaluate','combine']);p.add_argument('--out',required=True);p.add_argument('--workers',type=int,default=8)
    p.add_argument('--reference-split',choices=['train','test'],default='train')
    a=p.parse_args();require_compute(threads=a.workers)
    if a.phase=='prepare':prepare(a.out,a.workers,a.reference_split)
    else:globals()[a.phase](a.out,a.workers)
