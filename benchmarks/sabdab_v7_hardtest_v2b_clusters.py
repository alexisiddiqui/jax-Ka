"""Within-set profile-v2 components of known-reference screen remainders."""
from sabdab_v7_hardtest_v2b import *
from sabdab_v7_hardtest_v2b_assess import qdomains,matrix
import numpy as np

def run(name):
 rows=[r for r in read(R/('v2b-'+name+'-assessed.json')) if r['status']=='numbered' and not r['known_reference_rejection']]
 if not rows:
  save(name+'-clusters',dict(complexes=0,clusters=0,rows=[],edges=[],status='empty_screen_remainder'));return
 queries={v['sequence_key']:v['sequence'] for r in rows for v in r['antigen_sequences']};owners=defaultdict(set)
 for i,r in enumerate(rows):
  for v in r['antigen_sequences']:owners[v['sequence_key']].add(i)
 hitpath=search(name+'-within',queries,queries);edge_evidence={}
 for line in hitpath.open():
  v=parse(line)
  if qualifies(v) and v['identity']>=.4:
   for i in owners[v['query']]:
    for j in owners[v['target']]:
     if i!=j:edge_evidence.setdefault(tuple(sorted([i,j])),dict(reason='antigen_violation_either_orientation',alignment=v))
 numbered=read(R/'candidate-numbering.json')['numbered'];ds=[qdomains(r,numbered) for r in rows];heavy=[d['H'] for d in ds];light=[d.get('L',{}) for d in ds]
 hn,hd=matrix(heavy,heavy);ln,ld=matrix(light,light);h3n,h3d=matrix(heavy,heavy,True)
 for i in range(len(rows)):
  for j in range(i+1,len(rows)):
   if light[i] and light[j]:n=hn[i,j]+ln[i,j];d=hd[i,j]+ld[i,j]
   else:n=hn[i,j];d=hd[i,j]
   if n/d>=.7:edge_evidence.setdefault((i,j),dict(reason='CDR_violation',nident=int(n),denominator=int(d)))
   if h3n[i,j]/h3d[i,j]>=.8:edge_evidence.setdefault((i,j),dict(reason='H3_violation',nident=int(h3n[i,j]),denominator=int(h3d[i,j])))
 parent=list(range(len(rows)))
 def find(i):
  while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
  return i
 for i,j in edge_evidence:
  a=find(i);b=find(j);parent[b]=a
 components=defaultdict(list)
 for i,r in enumerate(rows):components[find(i)].append(r['unit_id'])
 clusters={uid:name+'-'+hashlib.sha256('\n'.join(sorted(members)).encode()).hexdigest()[:16] for members in components.values() for uid in members}
 memberships=[dict(set=r['set'],unit_id=r['unit_id'],instance=r['INSTANCE'],pdb_id=r['pdb_id'],kind=r['kind'],antibody_chains=([r['official']['Hchain'],r['official']['Lchain']] if 'official' in r else [v['chain'] for v in r['antibody_sequences'].values()]),antigen_chains=[v['chain'] for v in r['antigen_sequences']],cluster_id=clusters[r['unit_id']],status='screen_remaining_not_frozen_reference_closure_unassessed',native_records_reused_unchanged=(name=='nested')) for r in rows]
 edges=[dict(unit1=rows[i]['unit_id'],unit2=rows[j]['unit_id'],**v) for (i,j),v in edge_evidence.items()]
 result=dict(complexes=len(rows),clusters=len(components),kind_counts=dict(Counter(r['kind'] for r in rows)),pdb_entries=len({r['pdb_id'] for r in rows}),rows=memberships,edges=edges,status='within_screen_remainder_components_not_frozen',cluster_rule='Any profile-v2 antigen/CDR/H3 violation; antigen searched in both orientations; mixed Ab/VHH uses heavy-only CDR in either VHH orientation',profile_sha256=PROFILE,reference_scope_sha256=digest(R/'v2b-reference-scope.json'),job=os.environ['SLURM_JOB_ID'],cluster_bootstrap_unit='connected_component',no_bootstrap_samples_drawn=True)
 save(name+'-clusters',result);print(json.dumps({k:v for k,v in result.items() if k not in ['rows','edges']},indent=2),flush=True)
if __name__=='__main__':
 for name in sys.argv[1:]:run(name)
