"""Historical unit-count audit supplied in ~/fv-units-inbox/classify.py.

Inputs: ~/_runtime/abdata-v5/pool/{state.pkl,anarci.json,anarci-input.fasta,
cdr-identity.tsv,pool-v5/pinder.tsv}. Optional --ledger is the original PINDER
candidate ledger.tsv used for the audit's second pass. Historical UniProt
heuristics here reproduce motivating counts; production roles and assembly
use benchmarks/masif_partner_units.py ANARCI evidence.
"""
import argparse
from collections import Counter,defaultdict
import csv
import json
from pathlib import Path
import pickle


def load_inputs(root):
    root=Path(root)
    # Trusted local pool-builder snapshot, not an externally supplied pickle.
    with (root/'state.pkl').open('rb') as stream:state=pickle.load(stream)
    numbered=json.loads((root/'anarci.json').read_text())['numbered'];fasta={};key=None
    for line in (root/'anarci-input.fasta').read_text().splitlines():
        if line.startswith('>'):key=line[1:];fasta[key]=''
        else:fasta[key]+=line.strip()
    return dict(state=state,numbered=numbered,seq2key={v:k for k,v in fasta.items()},
        rows={r['id']:r for r in state['candidates']['pinder'][0]},
        v5={r['id'] for r in csv.DictReader((root/'pool-v5/pinder.tsv').open(),delimiter='\t')},
        cdr={r['id']:r for r in csv.DictReader((root/'cdr-identity.tsv').open(),delimiter='\t')})


def ab_seq(row):
    uniprot=[p.rsplit('_',1)[1] for p in row['id'].split('--')]
    if uniprot.count('UNDEFINED')!=1:return None,None
    i=uniprot.index('UNDEFINED');rl=tuple(row['_rl']);return rl[i],rl[1-i]


def run(root,ledger=None):
    data=load_inputs(root);rows=data['rows'];numbered=data['numbered'];seq2key=data['seq2key'];light_pdb=set()
    for row in rows.values():
        for seq in row['_rl']:
            if any(d['chain_type'] in 'KL' for d in numbered.get(seq2key.get(seq),[])):light_pdb.add(row['pdb_id'])
    counts=Counter();species=Counter()
    for rid in data['v5']:
        if rid not in data['cdr'] or data['cdr'][rid]['types']!='H':continue
        row=rows[rid];seq,_=ab_seq(row);domains=numbered.get(seq2key.get(seq),[]);sp=domains[0]['species'] if domains else 'n/a';species[sp]+=1
        camelid=sp in ('alpaca','llama','camel','dromedary','camelid','vicugna');has_light=row['pdb_id'] in light_pdb
        kind=('nanobody-like (camelid, no light chain in entry)' if camelid and not has_light else
              'Fab heavy (light chain in entry)' if has_light else 'heavy, no light chain seen (non-camelid)')
        counts[kind]+=1
    print('heavy-only Ab/Ag records in pool-v5:',sum(counts.values()))
    for kind,n in counts.most_common():print(f'  {n:4d}  {kind}')
    print('ANARCI species:',species.most_common())
    if ledger is None:
        print('Ledger-specific second pass omitted; supply --ledger to reproduce those counts.');return
    partners=defaultdict(set);ledger_chains=defaultdict(set)
    for row in rows.values():
        a,b=row['_rl'];u=[p.rsplit('_',1)[1] for p in row['id'].split('--')]
        if u==['UNDEFINED','UNDEFINED']:partners[a].add(row['pdb_id']);partners[b].add(row['pdb_id'])
    for row in csv.DictReader(Path(ledger).open(),delimiter='\t'):
        for part in row['id'].split('--'):
            chain,up=part.split('__')[1].rsplit('_',1)
            if up=='UNDEFINED':ledger_chains[row['pdb_id']].add(chain)
    extra=Counter()
    for rid in data['v5']:
        if rid not in data['cdr'] or data['cdr'][rid]['types']!='H':continue
        row=rows[rid];seq,_=ab_seq(row);domains=numbered.get(seq2key.get(seq),[]);sp=domains[0]['species'] if domains else 'n/a'
        if sp=='alpaca' or row['pdb_id'] in light_pdb:continue
        hl=row['pdb_id'] in partners.get(seq,set());n=len(ledger_chains.get(row['pdb_id'],()))
        extra[('heavy paired with another Ig chain in a PINDER dimer' if hl else 'no H-L dimer row',
            f'antibody chains contacting antigen in entry (ledger): {min(n,3)}'+('+' if n>=3 else ''))]+=1
    for key,n in sorted(extra.items()):print(n,key)


if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__);p.add_argument('--pool-root',type=Path,default=Path('~/_runtime/abdata-v5/pool').expanduser());p.add_argument('--ledger',type=Path);a=p.parse_args();run(a.pool_root,a.ledger)
