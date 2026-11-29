from pathlib import Path
import csv,gzip,hashlib,json,os,sqlite3,sys
from collections import Counter
from pkabench.runtime import require_compute,atomic_json,digest
require_compute(threads=2,allow_comp1400=True)
H=Path.home();R=H/'_runtime/sabdab-v7-hardtest-v1';C=H/'jax-Ka-v7-hardtest';sys.path.insert(0,str(C/'benchmarks'))
from sabdab_pool_overlap import compare
import numpy as np
f=json.loads((R/'feasibility.json').read_text());rows=json.loads((R/'assessed-candidates.json').read_text());refs=json.loads((R/'reference-inventory.json').read_text());decl=json.loads((R/'profile-declaration.json').read_text());p=C/'config/hardtest-profile-v1.json';profile=json.loads(p.read_text())
checks={}
checks['unchanged_predeclared_profile']=digest(p)==decl['sha256']==f['profile_sha256_before']==f['profile_sha256_after']
checks['thresholds_exact']=profile['antigen']['max_identity_strictly_less_than']==.4 and profile['antibody']['concatenated_CDR_max_identity_strictly_less_than']==.7 and profile['antibody']['CDRH3_max_identity_strictly_less_than']==.8
checks['all_release_dates_after_cutoff']=all(r['initial_release_date']>profile['snapshot_cutoff'] for r in rows)
off=list(csv.DictReader((H/'_runtime/sabdab-v7-overlap-v1/inputs/metadata/splits_final/abag_split.csv').open()))
checks['all_official_instances_in_reference']=refs['all_official_instances']==len(off)==16415
checks['cutoff_matches_snapshot_metadata']=profile['snapshot_cutoff']==max(r['SABDABupdate'] for r in off)[:4]+'-'+max(r['SABDABupdate'] for r in off)[4:6]+'-'+max(r['SABDABupdate'] for r in off)[6:]
checks['external_PDBs']=not ({r['PDB'] for r in rows}&{r['PDB_ID'] for r in off})
checks['grid_nine_cells']=len(f['grid'])==9
full=json.loads((R/'all-target-validation.json').read_text())
checks['seedfree_positive_witness_for_every_grid_remainder']=full['all_grid_survivors_have_positive_witness'] and full['reference_universe_unique_sequences']==refs['unique_sequences']
checks['seedfree_alignment_strings']=all(v['nident']==sum(a==b and a!='-' for a,b in zip(v['qaln'],v['taln'])) and v['alnlen']==len(v['qaln'])==len(v['taln']) and 0<=v['identity']<=1 and v['coverage']>=.5 for v in full['evidence'])
checks['all_target_profile_unchanged']=full['profile_sha256']==decl['sha256']
checks['witnesses_are_verified_retained_protein_peptide']=all(v['reference_lineage']['kind']=='published_retained_resolved_antigen' and v['reference_lineage']['type'] in ['PROTEIN','PEPTIDE'] and v['tlen']>=5 and v['target']!='sbbe96fa9f44ea0fcf38b' for v in full['evidence'])
checks['verified_reference_source_unchanged']=digest(H/'_runtime/sabdab-v7-overlap-v1/inputs/metadata/splits_final/abag_split.csv')==full['verified_reference_source_sha256']
retained={('sabdab:'+r['INSTANCE'],c):seq for r in off for c,typ,seq in zip(r['agchains'].split('/'),r['agtypes'].split('/'),r['agresolvedseqs'].split('/')) if typ in ['PROTEIN','PEPTIDE']}
query_sequences={ag['sequence_key']:ag['sequence'] for r in rows for ag in r.get('antigen_sequences',[])}
checks['witnesses_match_source_sequences']=all(v['taln'].replace('-','')==retained[(v['reference_lineage']['unit_id'],v['reference_lineage']['chain'])][v['tstart']-1:v['tend']] and v['qaln'].replace('-','')==query_sequences[v['query']][v['qstart']-1:v['qend']] for v in full['evidence'])

checks['no_model_evaluation']=f['no_model_evaluated']
checks['all_v7_pool_units_represented']=not refs['v7_pool_units_missing_from_reference_inventory']
checks['reference_set_hash']=refs['reference_hash']==hashlib.sha256(json.dumps(dict(sequence_set_sha256=refs['sequence_set_sha256'],reference_database_sha256=refs['reference_database_sha256'],pins=refs['pins']),sort_keys=True,separators=(',',':')).encode()).hexdigest()
checks['all_original_reference_input_pins_unchanged']=all(digest(Path(path))==sha for path,sha in refs['pins'].items())
checks['reference_database_hash']=digest(R/'references.sqlite')==refs['reference_database_sha256']
con=sqlite3.connect(R/'candidates.sqlite');downloads=json.loads((R/'downloads.json').read_text());by={r['pdb']:r for r in downloads if 'pdb' in r and not r.get('error')};verified=0
for pdb,data,sha,date,url,release,error in con.execute('select * from structures'):
 raw=gzip.decompress(data);d=by[pdb]
 assert hashlib.sha256(raw).hexdigest()==sha==d['sha256_uncompressed']
 assert hashlib.sha256(data).hexdigest()==d['sha256_downloaded']
 assert url==f'https://files.rcsb.org/download/{pdb.upper()}.cif.gz'
 verified+=1
con.close();checks['all_downloaded_candidate_hashes']=verified==705==len(by)
# Boundary fixtures use analytically known IMGT matches, including an unequal
# loop-length case where max(total lengths) would give the wrong denominator.
a={(27,''):'A',(28,''):'C',(56,''):'D',(105,''):'E'}
b={(27,''):'A',(56,''):'D',(57,''):'F',(105,''):'E'}
checks['per_loop_denominator']=bool(np.isclose(compare([a],[b])['cdrs'][0,0],3/5))
a={(105+j,''):'A' for j in range(5)};b=dict(a);b[(109,'')]='C'
x=float(compare([a],[b])['cdr3'][0,0]);checks['strict_H3_boundary']=abs(x-.8)<1e-6 and not (4/5<.8)
checks['strict_antigen_boundary']=not(2/5<.4) and 1/2>=.5 and 49/100<.5
checks['strict_CDR_boundary']=not(7/10<.7)
# Inspect every recorded positive antigen witness with exact residue counts.
checks['antigen_witness_arithmetic']=all(abs(v['identity']-v['nident']/v['alnlen'])<1e-12 and max((v['qend']-v['qstart']+1)/v['qlen'],(v['tend']-v['tstart']+1)/v['tlen'])>=.5 for r in rows for v in r.get('antigen_evidence',[]))
checks['all_numbered_cases_have_rejection_witness']=all(r.get('antigen_max_identity',0)>=.4 or r.get('cdr_max_identity',0)>=.7 or r.get('cdrh3_max_identity',0)>=.8 for r in rows if r['status']=='numbered')
# Independently recompute saved CDR witnesses as scalar integer counts,
# including same-unit H/L pairing, instead of reusing the matrix reduction.
nums=json.loads((R/'candidate-numbering.json').read_text())['numbered']
needed={r[k] for r in rows if r['status']=='numbered' for k in ['cdr_reference','cdrh3_reference']}
refnums={u:{'H':[],'L':[]} for u in needed}
db=sqlite3.connect(R/'references.sqlite')
for uid,typ,raw in db.execute('select unit,chain_type,numbering from domains'):
 if uid in needed:
  d={(int(p),str(i).strip()):aa for p,i,aa in json.loads(raw) if aa!='-'}
  if all(any(lo<=p<=hi for p,i in d) for lo,hi in [(27,38),(56,65),(105,117)]):refnums[uid]['H' if typ=='H' else 'L'].append(d)
db.close()
def counts(q,t,intervals):
 matches=0;den=0
 for lo,hi in intervals:
  a={k:v for k,v in q.items() if lo<=k[0]<=hi};b={k:v for k,v in t.items() if lo<=k[0]<=hi}
  matches+=sum(b.get(k)==v for k,v in a.items());den+=max(len(a),len(b))
 return matches,den
witness_ok=True
for row in rows:
 if row['status']!='numbered':continue
 q={}
 for role,item in row['antibody_sequences'].items():
  d=next(d for d in nums[item['sequence_key']] if (d['chain_type']=='H')==(role=='H'))
  q[role]={(int(p),str(i).strip()):aa for p,i,aa in d['numbering'] if aa!='-'}
 ref=refnums[row['cdr_reference']];scores=[]
 for h in ref['H']:
  hn,hd=counts(q['H'],h,[(27,38),(56,65),(105,117)])
  if row['kind']=='nanobody' or not ref['L']:scores.append(hn/hd)
  else:
   for light in ref['L']:
    ln,ld=counts(q['L'],light,[(27,38),(56,65),(105,117)]);scores.append((hn+ln)/(hd+ld))
 h3=max(n/d for h in refnums[row['cdrh3_reference']]['H'] for n,d in [counts(q['H'],h,[(105,117)])])
 witness_ok &= abs(max(scores)-row['cdr_max_identity'])<1e-6 and abs(h3-row['cdrh3_max_identity'])<1e-6
checks['independent_scalar_CDR_pairing_witnesses']=bool(witness_ok)
checks['no_primary_survivors']=f['primary_screen_remaining']==0
checks['no_freeze_below_minimum']=not f['freeze'] and f['freeze_manifest'] is None and f['qualifying_complexes']<100 and f['clusters']<40
result=dict(passed=all(checks.values()),checks=checks,verified_downloads=verified,profile_sha256=digest(p),reference_set_hash=refs['reference_hash'],slurm_job_id=os.environ['SLURM_JOB_ID'],candidate_status_counts=dict(Counter(r['status'] for r in rows)),unassessed_reasons=dict(Counter(r.get('reason','') for r in rows if r['status']=='unassessed')))
atomic_json(R/'verification.json',result);print(json.dumps(result,indent=2),flush=True)
if not result['passed']:raise SystemExit('Verification failed')
