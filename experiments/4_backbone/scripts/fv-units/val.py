"""Historical validation count audit supplied in ~/fv-units-inbox/val.py.

Inputs: ~/_runtime/abdata-v5/pool/{state.pkl,anarci.json,anarci-input.fasta,
cdr-identity.tsv,pool-v5/pinder.tsv}. The supplied script's ledger-derived
count was unused in its result; no ledger is required here. These historical
UniProt/species labels are not production Fv role assignments.
"""
import argparse
from collections import Counter
from pathlib import Path
from classify import load_inputs,ab_seq


def run(root):
    data=load_inputs(root);rows=data['state']['validation']['pinder'];counts=Counter()
    print('val rows',len(rows),'Ab/Ag',sum(r['stratum']=='Ab/Ag' for r in rows))
    for row in rows:
        if row['stratum']!='Ab/Ag':continue
        seq,_=ab_seq(row)
        if seq is None:counts['no single antibody chain']+=1;continue
        domains=data['numbered'].get(data['seq2key'].get(seq),[]);types=''.join(sorted({d['chain_type'] for d in domains})) or 'unnumbered'
        species=domains[0]['species'] if domains else 'n/a'
        kind=('nanobody (camelid H, 1 Ab chain)' if types=='H' and species=='alpaca' else
              'Fab heavy' if types=='H' else 'Fab light' if types in ('K','L') else f'other ({types})')
        counts[kind]+=1
    for kind,n in counts.most_common():print(n,kind)


if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__);p.add_argument('--pool-root',type=Path,default=Path('~/_runtime/abdata-v5/pool').expanduser());run(p.parse_args().pool_root)
