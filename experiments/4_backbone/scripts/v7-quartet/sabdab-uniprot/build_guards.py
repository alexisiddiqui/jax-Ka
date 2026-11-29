"""Add SIFTS antigen-only guards without removing any existing exclusion."""
import argparse
from collections import Counter, defaultdict
import copy
import csv
import gzip
import itertools
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from pkabench.runtime import atomic_json, digest, require_compute
from pkatrain import production_residue as pr
from pkatrain.production_v7 import Pool


def packed(v):
    return v['class'], v['side_a'], frozenset(v['groups']), tuple(v['guard_ids'])


def audit_pairs(pairs, old, new):
    counts = Counter()
    for a,b in pairs:
        if old[a][0] != 2 or old[b][0] != 2: continue
        kind = 'sabdab-sabdab' if a.startswith('sabdab:') and b.startswith('sabdab:') else 'pinder-pinder' if a.startswith('pinder:') and b.startswith('pinder:') else 'pinder-sabdab'
        before = pr.chain_guard(old[a], old[b]); after = pr.chain_guard(new[a], new[b])
        counts['candidates'] += 1; counts[kind+'_candidates'] += 1
        if before: counts['guarded_before'] += 1
        if after: counts['guarded_after'] += 1
        if before and not after: raise AssertionError('guard became weaker: '+a+' '+b)
        if after and not before:
            counts['newly_guarded'] += 1; counts[kind+'_newly_guarded'] += 1
    for key in ('candidates','guarded_before','guarded_after','newly_guarded',
                'sabdab-sabdab_newly_guarded','pinder-sabdab_newly_guarded','pinder-pinder_newly_guarded'):
        counts.setdefault(key,0)
    return dict(counts)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('base-config','units','sifts','headers','pinder-fv-root','output'):ap.add_argument('--'+name,required=True)
    a=ap.parse_args();require_compute(threads=4,allow_comp1400=True)
    out=Path(a.output);out.mkdir(exist_ok=True,parents=True)
    pool=Pool(a.base_config)
    old_json=json.loads(Path(pool.resolve(pool.config['chain_metadata'])).read_text())
    new=copy.deepcopy(old_json)
    units={r['unit_id']:r for r in pq.read_table(a.units).to_pylist()}
    selected={r['id']:r for r in pool.manifests['sabdab']['records']
              if r['split']=='val' or r['split']=='train' and r['min_fraction']<=.5+1e-12}
    pdbs={units['sabdab:'+cid]['pdb_id'].lower() for cid in selected}
    mapping=defaultdict(list)
    with gzip.open(a.sifts,'rt') as f:
        reader=csv.DictReader((line for line in f if not line.startswith('#')),delimiter='\t')
        assert {'PDB','CHAIN','SP_PRIMARY'}<=set(reader.fieldnames),reader.fieldnames
        for row in reader:
            if row['PDB'].lower() in pdbs:
                mapping[row['PDB'].lower(),row['CHAIN']].append(row)
    receipt=dict(url='https://ftp.ebi.ac.uk/pub/databases/msd/sifts/flatfiles/tsv/pdb_chain_uniprot.tsv.gz',
        downloaded_http_date=next(l.split(': ',1)[1] for l in Path(a.headers).read_text().splitlines() if l.startswith('Date: ')),
        sha256=digest(a.sifts),bytes=Path(a.sifts).stat().st_size,
        http_headers_sha256=digest(a.headers),units_sha256=digest(a.units),
        base_chain_metadata_sha256=pool.config['chain_metadata_sha256'],
        rule='exact source PDB id plus source_author_chains; union all SIFTS segments/accessions; no inferred chain or accession',
        antibody_rule='SAbDab antibodies UNDEFINED and never queried. Added UniProt tokens are antigen-only on both sources. All legacy tokens retained.',
        namespace='uniprot-antigen: (shared by SAbDab and PINDER; prevents new antibody matches)',records={})
    coverage={s:Counter() for s in ('train','val')}
    for cid,row in selected.items():
        uid='sabdab:'+cid;unit=units[uid];chains=[];accessions=set()
        counts=coverage[row['split']];counts['records']+=1
        for c in unit['chains']:
            antibody=c['side']=='A'
            evidence=[]
            if not antibody:
                for author in c['source_author_chains']:
                    evidence.extend(mapping.get((unit['pdb_id'].lower(),author),[]))
            uni=sorted({r['SP_PRIMARY'] for r in evidence if r['SP_PRIMARY'] and r['SP_PRIMARY']!='UNDEFINED'})
            chains.append(dict(chain=c['chain'],side=c['side'],source_author_chains=c['source_author_chains'],
                sequence_key=c['sequence_key'],uniprots=uni or ['UNDEFINED'],sifts_rows=evidence,
                status='antibody_non_matching' if antibody else 'mapped' if uni else 'unmapped'))
            if antibody:
                counts['antibody_chains']+=1
                assert not evidence and not uni
            else:
                counts['antigen_chains']+=1
                counts['mapped_antigen_chains' if uni else 'unmapped_antigen_chains']+=1
                accessions.update(uni)
        counts['records_with_mapped_antigen' if accessions else 'records_without_mapped_antigen']+=1
        receipt['records'][uid]=dict(pdb_id=unit['pdb_id'],split=row['split'],chains=chains)
        entry=new[uid]
        entry['guard_ids']=list(dict.fromkeys(entry['guard_ids']+['uniprot-antigen:'+u for u in sorted(accessions)]+['UNDEFINED']))
        entry['antigen_uniprots']=sorted(accessions) or ['UNDEFINED']
        entry['antibody_uniprot']='UNDEFINED'
        entry['uniprot_status']='SIFTS exact source author-chain mapping; antigen only; unknown=UNDEFINED'
    # Fv legacy UniProt arrays are sorted unions, not side-indexed. Resolve
    # antigen accessions from the pinned Ag alias residue provenance instead.
    pinder_records={}
    for uid,entry in new.items():
        if not uid.startswith('pinder:') or entry['class']!=2:continue
        cid=uid.split(':',1)[1]
        if '__fv__' in cid:
            path=Path(a.pinder_fv_root)/cid/'structure.json'
            frame=json.loads(path.read_text());antigens=set();aliases=[]
            for alias,annotation in frame['alias_residue_maps'].items():
                agchains={r['original'][0] for r in annotation['parts']['Ag']}
                parts=[(pr.chain_name(p.split('__')[1].rsplit('_',1)[0]),p.rsplit('_',1)[1]) for p in alias.split('--')]
                matches=[u for chain,u in parts if chain in agchains]
                assert len(matches)==1,(cid,alias,agchains,parts)
                antigens.update(u for u in matches if u!='UNDEFINED')
                aliases.append(dict(id=alias,antigen_source_chains=sorted(agchains),antigen_uniprots=matches))
            pinder_records[uid]=dict(structure_sha256=digest(path),antigen_aliases=aliases)
        else:
            uni=pr.chain_uniprot(cid)
            assert len(uni)==2 and uni.count('UNDEFINED')==1,(cid,uni)
            assert uni[entry['side_a']]=='UNDEFINED',(cid,entry,uni)
            antigens={uni[1-entry['side_a']]}-{'UNDEFINED'}
            pinder_records[uid]=dict(source_id=cid,antibody_side_a=entry['side_a'])
        assert antigens<=set(entry['guard_ids']),(uid,antigens,entry)
        entry['antigen_uniprots']=sorted(antigens) or ['UNDEFINED']
        entry['guard_ids']=entry['guard_ids']+['uniprot-antigen:'+u for u in sorted(antigens)]
        pinder_records[uid]['antigen_uniprots']=entry['antigen_uniprots']
    receipt['pinder_antigen_records']=pinder_records
    for uid,entry in new.items():
        assert set(old_json[uid]['guard_ids'])<=set(entry['guard_ids'])
        assert entry['groups']==old_json[uid]['groups']
        assert (entry['class'],entry['side_a'])==(old_json[uid]['class'],old_json[uid]['side_a'])
    receipt['coverage']={s:dict(c) for s,c in coverage.items()}
    receipt['pinder_antigen_namespace_records']=len(pinder_records)
    atomic_json(out/'sabdab-uniprot-mapping.json',receipt)
    atomic_json(out/'chain-metadata-uniprot.json',new)
    cfg=copy.deepcopy(pool.config)
    cfg.update(name='pool-v7-native-v1-pesto-uniprot',chain_metadata='chain-metadata-uniprot.json',
        chain_metadata_sha256=digest(out/'chain-metadata-uniprot.json'),
        uniprot_mapping='sabdab-uniprot-mapping.json',uniprot_mapping_sha256=digest(out/'sabdab-uniprot-mapping.json'))
    cfg['sources']['sabdab'].update(hotspot='${V7_SABDAB}/store-hotspot-v7sabdab',require_hotspot=True)
    atomic_json(out/'pool-v7-native-v1-pesto-uniprot.json',cfg)
    # All old guards survive globally by token/group inclusion, also checked explicitly below.
    before={uid:packed(v) for uid,v in old_json.items()};after={uid:packed(v) for uid,v in new.items()}
    records=[r for r in pool.rows.values() if r['split']=='train' and r['min_fraction']<=.5+1e-12]
    abag=sorted(r['id'] for r in records if before[r['id']][0]==2)
    universe=audit_pairs(itertools.combinations(abag,2),before,after)
    rows=[]
    for seed in (17,29,43):
        for epoch in range(1,21):
            raw=pool.policy.plans(records,np.random.default_rng((seed,epoch,1)))
            bucket={r['id']:pool.policy.bucket(r['n']) for r in records}
            b,bi=pr.chain_regroup(raw,before,bucket,8)
            n,ni=pr.chain_regroup(raw,after,bucket,8)
            assert b==n and bi==ni
            assert Counter(c for batch in n for c in batch)==Counter(r['id'] for r in records)
            count=lambda plans:sum(sum(after[c][0]==2 for c in batch)>=8 for batch in plans)
            actual=audit_pairs((p for batch in n for p in itertools.combinations(batch,2)),before,after)
            rows.append(dict(seed=seed,epoch=epoch,paired_batches=len(n),
                abag_batches_raw=count(raw),abag_batches_regrouped_before=count(b),abag_batches_regrouped_after=count(n),
                abag_units=ni['abag'],unpaired_abag=ni['unpaired_abag'],**actual))
    audit=dict(passed=True,coverage=receipt['coverage'],all_train_abag_pair_universe=universe,
               epochs=rows,regroup_minimum=8,regroup_identical=True,guard_monotone=True,
               exact_sequence_and_group_tokens_preserved=True,
               residue_quartets='Within-complex non-contact residue pairs; cross-complex chain identity guards do not apply. Sampler unchanged.',
               implementation_sha256=digest(__file__))
    atomic_json(out/'uniprot-guard-audit.json',audit)
    with (out.parent/'epoch-guard-counts.tsv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t');w.writeheader();w.writerows(rows)
    # New-config smokes reuse already-fetched native frames; verify their new guards explicitly.
    ids=json.loads((Path(a.base_config).parent.parent/'smoke-legacy-buckets-ids.json').read_text())
    ids_ab=[c for c in ids['paired'] if after[c][0]==2]
    available=[(a,b) for a,b in itertools.combinations(ids_ab,2) if pr.chain_guard(after[a],after[b]) is None]
    assert len(ids_ab)>=8 and len(available)>=16,(ids,available)
    atomic_json(out.parent/'smoke-ids.json',ids)
    print(json.dumps(dict(coverage=receipt['coverage'],universe=universe,epoch1=[r for r in rows if r['epoch']==1],smoke_available_abag_pairs=len(available)),indent=2),flush=True)


if __name__=='__main__':main()
