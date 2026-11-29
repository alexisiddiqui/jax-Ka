"""Packed PDBe accession lookup for full-Fv units lacking local annotations."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import time
from urllib.request import urlopen, Request
from urllib.error import HTTPError

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from pkabench.runtime import atomic_json, digest, require_compute
from pkatrain.augmentation_store import AugmentationStore, ReleaseWriter


def lookup(pdb):
    started=time.monotonic();url='https://www.ebi.ac.uk/pdbe/api/mappings/uniprot/'+pdb
    try:
        with urlopen(Request(url,headers={'User-Agent':'jax-Ka-AFDB-coverage/1'}),timeout=20) as response:
            data=response.read(16*1024**2+1)
        if len(data)>16*1024**2:raise ValueError('PDBe mapping response too large')
        body=json.loads(data)
        proteins=body.get(pdb,{}).get('UniProt',{})
        authors={};labels={}
        for accession, protein in proteins.items():
            for mapping in protein.get('mappings',[]):
                for target,key in [(authors,'chain_id'),(labels,'struct_asym_id')]:
                    if mapping.get(key):target.setdefault(mapping[key],set()).add(accession)
        meta=dict(pdb=pdb,status='mapped' if proteins else 'no_mapping',authors={k:sorted(v) for k,v in authors.items()},
            labels={k:sorted(v) for k,v in labels.items()},source_url=url,response_sha256=hashlib.sha256(data).hexdigest())
        return meta|dict(wall_s=time.monotonic()-started),{'response_json':np.frombuffer(data,np.uint8)}
    except Exception as exc:
        return dict(pdb=pdb,status='no_mapping' if isinstance(exc,HTTPError) and exc.code==404 else 'lookup_error',
            error=type(exc).__name__+':'+str(exc),wall_s=time.monotonic()-started),{}


def run(args):
    require_compute(threads=args.workers+1)
    if not 1<=args.workers<=8:raise ValueError('PDBe request concurrency is capped at eight')
    rows=pq.read_table(args.census/'units.parquet').to_pylist()
    pdbs=sorted({r['id'][8:12] if r['source']=='sabdab' else r['id'][:4] for r in rows if r['source']=='sabdab' or '__fv__' in r['id']})
    provenance=dict(kind='pdbe-accession-metadata-v1',pdbs=pdbs,census_sha256=digest(args.census/'manifest.json'))
    if not (args.cache/'manifest.json').exists():
        with ReleaseWriter(args.cache,provenance,zstd_level=1) as writer:
            todo=[p for p in pdbs if p not in writer.ids]
            with ThreadPoolExecutor(args.workers) as pool:
                for start in range(0,len(todo),args.workers*2):
                    for meta,arrays in pool.map(lookup,todo[start:start+args.workers*2]):
                        writer.add(meta['pdb'],meta,arrays,summary=dict(status=meta['status']))
                    writer.checkpoint()
                    atomic_json(args.cache/'progress.json',dict(processed=len(writer.ids),total=len(pdbs)))
            writer.finish(expected_ids=pdbs)
    with args.afdb_manifest.open() as stream:
        models={r['accession']:r for r in csv.DictReader(stream,delimiter='\t')}
    cache=AugmentationStore(args.cache)
    try:
        lookup_rows={p:cache.raw(p)['metadata'] for p in pdbs}
    finally:cache.close()
    changed=0
    for row in rows:
        if row['source']!='sabdab' and '__fv__' not in row['id']:continue
        pdb=row['id'][8:12] if row['source']=='sabdab' else row['id'][:4]
        metadata=lookup_rows[pdb]
        fv=None
        if row['source']=='pinder':
            fv=json.loads((args.runtime/'pretraining/pinder-pkai-fv-v1/entries'/row['id']/'structure.json').read_text())
        for chain in row['chains']:
            authors=chain['author_chains']
            if fv:
                field='RCSB_antigen_chain' if chain['chain']=='G' else ('RCSB_own_chain' if chain['chain']==fv['chosen_own_family'] else 'RCSB_partner_chain')
                authors=[fv['assembly'].get(field,'')]
            accessions=sorted({acc for author in authors for acc in metadata.get('authors',{}).get(author,[])})
            existing={c['accession']:c for c in chain['candidates']}
            for acc in accessions:
                if acc in existing:continue
                old=models.get(acc)
                existing[acc]=dict(accession=acc,availability='unqueried' if old is None else ('cached' if old['status']=='ok' else 'historical_absent'),legacy=old)
                changed+=1
            chain['candidates']=[existing[a] for a in sorted(existing)]
            chain['pdbe_lookup_status']=metadata['status']
            chain['accession_mapping_status']+=';pdbe_author_mapping' if accessions else ';pdbe_'+metadata['status']+'_no_author_match'
    args.output.mkdir(parents=True,exist_ok=False)
    pq.write_table(pa.Table.from_pylist(rows),args.output/'units.parquet',compression='zstd')
    summary=dict(status='af_census_with_pdbe_metadata_complete',units=len(rows),added_accession_candidates=changed,
        pdbe_statuses=dict(Counter(r['status'] for r in lookup_rows.values())),
        datasets={s:dict(units=sum(r['source']==s for r in rows),chains_with_accession=sum(bool(c['candidates']) for r in rows if r['source']==s for c in r['chains']),
            units_with_candidate=sum(any(c['candidates'] for c in r['chains']) for r in rows if r['source']==s),
            antibody_chains_with_candidate=sum(bool(c['candidates']) for r in rows if r['source']==s for c in r['chains'] if c['chain_class']=='antibody'),
            antigen_chains_with_candidate=sum(bool(c['candidates']) for r in rows if r['source']==s for c in r['chains'] if c['chain_class']=='antigen')) for s in ['pinder','pkpdb','sabdab']},
        sequence_or_geometry_qualification=False,release_active=False)
    atomic_json(args.output/'summary.json',summary)
    atomic_json(args.output/'manifest.json',dict(kind='afdb-v7-candidate-census-v2',inputs={str(args.census/'manifest.json'):digest(args.census/'manifest.json'),
        str(args.cache/'manifest.json'):digest(args.cache/'manifest.json'),str(args.afdb_manifest):digest(args.afdb_manifest)},
        files={'units.parquet':digest(args.output/'units.parquet'),'summary.json':digest(args.output/'summary.json')}))
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['census','cache','afdb-manifest','runtime','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--workers',type=int,default=6)
    run(p.parse_args())
