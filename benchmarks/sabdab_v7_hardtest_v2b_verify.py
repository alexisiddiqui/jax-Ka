"""Independent source/threshold/witness checks for the v2b continuation."""
from sabdab_v7_hardtest_v2b import *
from sabdab_v7_hardtest_v2b_assess import qdomains,domain,INTERVALS
import pyarrow.parquet as pq

def counts(q,t,intervals):
 n=d=0
 for lo,hi in intervals:
  a={p:v for p,v in q.items() if lo<=p[0]<=hi};b={p:v for p,v in t.items() if lo<=p[0]<=hi}
  n+=sum(b.get(p)==v for p,v in a.items());d+=max(len(a),len(b))
 return n,d

def verify():
 checks={};checks['profile_hash_unchanged']=digest(P)==PROFILE
 checks['profile_and_addendum_declaration_pins_unchanged']=all(digest(p)==h for p,h in read(R/'profile-declaration.json')['pins'].items())
 checks['run41_files_byte_unchanged']=all(digest(p)==h for p,h in read(R/'v2b-run41-pins.json').items())
 checks['run39_files_byte_unchanged']=all(digest(V/n)==h for n,h in read(R/'v1-input-pins.json').items())
 checks['run39_source_files_unchanged']=all(digest(p)==h for p,h in read(V/'source-pins.json')['files'].items())
 checks['CPU_exact_2G']=os.environ['SLURM_MEM_PER_CPU']=='2048' and not os.environ.get('SLURM_JOB_GPUS')
 scope=read(R/'v2b-reference-scope.json');checks['reference_route_and_train_pool_pins']=all(digest(p)==h for p,h in scope['pins'].items())
 official=list(csv.DictReader((H/'_runtime/sabdab-v7-overlap-v1/inputs/metadata/splits_final/abag_split.csv').open()));off={r['INSTANCE']:r for r in official}
 train=set(scope['train_unit_ids']);checks['official_train_all_instances_any_qualification']={u for u in train if u.startswith('sabdab:')}=={'sabdab:'+r['INSTANCE'] for r in official if r['ab_ag_split']=='train'}
 checks['no_official_validation_units_in_training'] = not({u for u in train if u.startswith('sabdab:')}&{'sabdab:'+r['INSTANCE'] for r in official if r['ab_ag_split']=='test'})
 for source in ['pinder','pkpdb']:
  expected={r['unit_id'] for r in csv.DictReader((T/'pools-v2'/(source+'.tsv')).open(),delimiter='\t')};checks[source+'_train_exact_unit_scope']={u for u in train if u.startswith(source+':')}==expected
 artifacts=read(R/'v2b-train-donor-artifacts.json');checks['all_routed_donors_have_train_recipient']=all(a['recipient'] in train for a in artifacts)
 checks['all_routed_donor_accessions_in_reference']={'afdb:'+a['accession'] for a in artifacts}==set(scope['donor_unit_ids'])
 sanity=read(R/'v2b-search-sanity.json');independent={}
 for line in (R/'v2b-sanity/all-hits.tsv').open():
  fields=line.rstrip('\n').split('\t');q,t,qa,ta=fields[:4]
  if q+'|'+t in sanity['expected']:
   qs,qe,ql,ts,te,tl=map(int,fields[4:]);independent[q+'|'+t]=(qa==ta and '-' not in qa and qs==ts==1 and qe==ql==te==tl==len(qa))
 checks['all_twelve_spike_copies_exact_100_100']=len(sanity['expected'])==12 and set(independent)==set(sanity['expected']) and all(independent.values())
 controls=read(R/'v2b-control-selection.json')['controls'];checks['run41_controls_227_53_1671_reused']=[r['length'] for r in controls[:3]]==[227,53,1671]
 candidate_antigens={v['sequence_key']:v['sequence'] for name in ['nested','external'] for r in read(R/('v2b-'+name+'-inputs.json')) for v in r.get('antigen_sequences',[])}
 ordered=sorted(candidate_antigens,key=lambda k:(len(candidate_antigens[k]),k))
 def entropy(s):return -sum(n/len(s)*math.log2(n/len(s)) for n in Counter(s).values())
 lc=[k for k in ordered if k not in [r['key'] for r in controls[:3]] and len(candidate_antigens[k])>=8 and entropy(candidate_antigens[k])<=3]
 expected_extra=[ordered[0],min(lc,key=lambda k:(entropy(candidate_antigens[k]),k)),ordered[len(ordered)//2]]
 checks['shortest_repeat_median_extra_controls']=[r['key'] for r in controls[3:]]==expected_extra
 numbered=read(R/'candidate-numbering.json')['numbered'];allchecks=[];total_witnesses=0;summary={}
 native_inputs=read(R/'v2b-nested-inputs.json');pool=list(csv.DictReader((T/'pools-v2/sabdab-val.tsv').open(),delimiter='\t'))
 checks['nested_all_573_exact_operational_validation_members']={r['unit_id'] for r in native_inputs}=={r['unit_id'] for r in pool} and len(native_inputs)==len(pool)==573
 con=sqlite3.connect(f'file:{V}/references.sqlite?mode=ro',uri=True);refs=dict(con.execute('select key,sequence from sequences'));refunits=defaultdict(set)
 for u,c,k,kind in con.execute('select * from memberships'):refunits[k].add(u)
 nested_refs={m['key'] for m in read(R/'v2b-train-memberships.json')};con.close()
 for name in ['nested','external']:
  rows=read(R/('v2b-'+name+'-assessed.json'));feas=read(R/('v2b-'+name+'-feasibility.json'));command=read(R/('v2b-'+name+'-command.json'));cmd=command['commands'][2]
  checks[name+'_nofilter_unmasked_command']=all(cmd[cmd.index(flag)+1]==val for flag,val in [('--prefilter-mode','2'),('--mask','0'),('--mask-lower-case','0'),('--comp-bias-corr','0'),('--alignment-mode','3'),('-a','1'),('--min-seq-id','0'),('--max-seqs','1000000'),('--max-accept','1000000'),('--max-rejected','1000000')])
  expected={v['sequence_key']:v['sequence'] for r in read(R/('v2b-'+name+'-inputs.json')) for v in r.get('antigen_sequences',[])}
  checks[name+'_every_available_antigen_queried']=load_fasta(R/('v2b-'+name)/'query.fasta')==expected
  tr=load_fasta(R/('v2b-'+name)/'reference.fasta');checks[name+'_reference_exact_scope']=set(tr)==(nested_refs if name=='nested' else set(refs)) and all(refs[k]==s for k,s in tr.items())
  checks[name+'_all_hits_file_hash']=digest(R/('v2b-'+name)/'all-hits.tsv')==command['all_hits_sha256']
  good=[r for r in rows if r['status']=='numbered'];antigen_valid=True;ab_valid=True
  for r in good:
   qd=qdomains(r,numbered);ref=r['cdr_reference_numbering'];h=domain(ref['H']);l=domain(ref['L']);n,d=counts(qd['H'],h,INTERVALS)
   if r['kind']=='antibody' and l:
    nn,dd=counts(qd['L'],l,INTERVALS);n+=nn;d+=dd
   h3n,h3d=counts(qd['H'],domain(r['cdrh3_reference_numbering']),[(105,117)])
   ab_valid &= n==r['cdr_nident'] and d==r['cdr_denominator'] and n/d==r['cdr_max_identity'] and h3n==r['cdrh3_nident'] and h3d==r['cdrh3_denominator'] and h3n/h3d==r['cdrh3_max_identity']
   if name=='nested':ab_valid &= r['cdr_reference'] in train|set(scope['donor_unit_ids']) and r['cdrh3_reference'] in train|set(scope['donor_unit_ids'])
   for v in r['antigen_evidence']:
    total_witnesses+=1;q=expected[v['query']];t=refs[v['target']];qa=v['qaln'];ta=v['taln']
    ok=qa.replace('-','')==q[v['qstart']-1:v['qend']] and ta.replace('-','')==t[v['tstart']-1:v['tend']] and v['identity']==sum(a==b and a!='-' for a,b in zip(qa,ta))/len(qa) and v['paired']==sum(a!='-' and b!='-' for a,b in zip(qa,ta)) and qualifies(v)
    if name=='nested':ok &= v['target'] in nested_refs
    antigen_valid &= ok
  checks[name+'_independent_scalar_CDR_witness_arithmetic']=bool(ab_valid);checks[name+'_source_exact_antigen_witness_arithmetic']=bool(antigen_valid)
  checks[name+'_primary_counts_reproduce']=feas['remaining']==sum(not r['known_reference_rejection'] for r in good)
  checks[name+'_grid_nine_cells_reproduce']=len(feas['grid'])==9 and all(cell['known_reference_screen_remaining']==sum(r['antigen_max_identity']<cell['antigen_threshold'] and r['cdr_max_identity']<cell['cdr_threshold'] and r['cdrh3_max_identity']<.8 for r in good) for cell in feas['grid'])
  summary[name]=dict(input=len(rows),numbered=len(good),primary_remaining=feas['remaining'],grid_remaining=[c['known_reference_screen_remaining'] for c in feas['grid']])
 # Independently reconstruct the small within-set edge graph and components.
 for name in ['nested','external']:
  cluster=read(R/('v2b-'+name+'-clusters.json'));rows=[r for r in read(R/('v2b-'+name+'-assessed.json')) if r['status']=='numbered' and not r['known_reference_rejection']]
  ids={r['unit_id'] for r in rows};recorded={r['unit_id']:r['cluster_id'] for r in cluster['rows']};edges=set();owners=defaultdict(set)
  for r in rows:
   for a in r['antigen_sequences']:owners[a['sequence_key']].add(r['unit_id'])
  if rows:
   for line in (R/('v2b-'+name+'-within/all-hits.tsv')).open():
    a=parse(line)
    if qualifies(a) and a['identity']>=.4:
     edges.update(tuple(sorted([u,w])) for u in owners[a['query']] for w in owners[a['target']] if u!=w)
  domains={r['unit_id']:qdomains(r,numbered) for r in rows}
  ordered=sorted(ids)
  for ix,u in enumerate(ordered):
   for w in ordered[ix+1:]:
    q=domains[u];t=domains[w];nn,dd=counts(q['H'],t['H'],INTERVALS)
    if q.get('L') and t.get('L'):
     ln,ld=counts(q['L'],t['L'],INTERVALS);nn+=ln;dd+=ld
    hn,hd=counts(q['H'],t['H'],[(105,117)])
    if nn/dd>=.7 or hn/hd>=.8:edges.add((u,w))
  saved_edges={tuple(sorted([edge['unit1'],edge['unit2']])) for edge in cluster['edges']}
  checks[name+'_all_within_set_edges_reproduce_scalar']=edges==saved_edges
  parent={u:u for u in ids}
  def find(u):
   while parent[u]!=u:parent[u]=parent[parent[u]];u=parent[u]
   return u
  for u,w in edges:parent[find(w)]=find(u)
  checks[name+'_components_exact_and_complete']=set(recorded)==ids and len(set(recorded.values()))==cluster['clusters']==len({find(u) for u in ids}) and all((find(u)==find(w))==(recorded[u]==recorded[w]) for u in ids for w in ids)
 checks['nested_gate_fails_even_upper_bound']=read(R/'v2b-nested-feasibility.json')['remaining']<100 and read(R/'v2b-nested-clusters.json')['clusters']<40
 # Analytic profile-v2 boundaries; no implementation mirror with production parser.
 base=dict(qlen=100,tlen=100,paired=20,qcov=.5,tcov=.2)
 checks['antigen_20_pair_boundary']=qualifies(base) and not qualifies(dict(base,paired=19))
 checks['short_reference_cannot_trigger_domain_coverage']=not qualifies(dict(base,tlen=29,qcov=.49,tcov=1)) and qualifies(dict(base,tlen=30,qcov=.49,tcov=1))
 checks['peptide_8_pair_half_coverage_boundary']=qualifies(dict(base,qlen=29,paired=8,qcov=.5)) and not qualifies(dict(base,qlen=29,paired=7,qcov=1)) and not qualifies(dict(base,qlen=29,paired=8,qcov=.49,tcov=1))
 checks['strict_identity_cutoffs']=not(2/5<.4) and not(7/10<.7) and not(4/5<.8)
 save('verification',dict(status='passed' if all(checks.values()) else 'failed',passed=sum(checks.values()),total=len(checks),checks=checks,summary=summary,source_checked_antigen_witnesses=total_witnesses,job=os.environ['SLURM_JOB_ID'],profile_sha256=PROFILE))
 print(json.dumps(dict(checks=checks,summary=summary),indent=2),flush=True);assert all(checks.values()),checks
if __name__=='__main__':verify()
