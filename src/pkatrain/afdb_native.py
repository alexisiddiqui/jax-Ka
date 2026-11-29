"""Exact frozen native adapters shared by AF augmentation census and pilot."""
import gzip
import io
import json
from pathlib import Path

import numpy as np

from pkabench.runtime import digest
from .augmentation_store import AugmentationStore
from .production_graphs import ProductionStore


def atom_sha256(atoms):
    import hashlib
    h = hashlib.sha256()
    for field in ['chain_id', 'res_id', 'ins_code', 'res_name', 'atom_name', 'element']:
        h.update(json.dumps(getattr(atoms, field).tolist(), separators=(',', ':')).encode())
    h.update(np.asarray(atoms.coord, np.float32).tobytes())
    return h.hexdigest()


def load_native(row, *, runtime, audit, native_root):
    """Replay native atoms and query tensors without modifying any source."""
    import biotite.structure as struc
    from biotite.structure.io import pdbx
    from jaxpropka.parameters import ALPHABET, THREE_TO_INDEX
    from jaxpropka.topology import load_topology
    from . import production_graphs as pg
    runtime, audit, native_root = map(Path, [runtime, audit, native_root])
    source, cid, uid = row['source'], row['id'], row['unit_id']
    for pin in row['input_pins']:
        if digest(pin['path']) != pin['sha256']:
            raise ValueError('Frozen input changed: ' + pin['path'])
    split = 'train' if row['operational_role'] == 'train' else 'val'
    extra={};repaired=row.get('native_adapter')=='sabdab-repair-v2'
    if row.get('native_adapter') and not repaired:raise ValueError('Unknown native AF adapter')
    if repaired:
        from .afdb_repaired import load_repaired
        atoms,graph,meta,extra=load_repaired(row);topology=None
    elif source == 'sabdab':
        with AugmentationStore(audit / 'sabdab/prepared') as store:
            frame = store.raw(uid)
        meta = frame['metadata']['structure']
        file = pdbx.CIFFile.read(io.StringIO(frame['arrays']['canonical_cif'].tobytes().decode()))
        atoms = pdbx.get_structure(file, model=1, altloc='occupancy', use_author_fields=True, include_bonds=True)
        topology = load_topology(atoms, gap_policy='cap', freeze_disulfides=True)
    elif source == 'pinder':
        cifs = [p['path'] for p in row['input_pins'] if Path(p['path']).name == 'AB.cif.gz']
        if len(cifs) != 1:
            raise ValueError('Ambiguous PINDER native coordinate input')
        with gzip.open(cifs[0], 'rt') as stream:
            file = pdbx.CIFFile.read(stream)
        atoms = pdbx.get_structure(file, model=1, altloc='occupancy', use_author_fields=True, include_bonds=True)
        topology = load_topology(atoms, gap_policy='cap', freeze_disulfides=True)
        patch_path = native_root / 'native-patches-v2/training/gqt-production-v2/pinder/store-v2'
        store = ProductionStore(patch_path)
        try:
            graph = store.raw(cid) if cid in store.by_id else None
        finally:
            store.close()
        if graph is None:
            if '__fv__' in cid:
                from .native_paired_graph import build
                entry=Path(cifs[0]).parent
                labels=json.loads((entry/'labels.json').read_text());sites=json.loads((entry/'sites.json').read_text())
                aliases={'NTR':'NTERM','CTR':'CTERM'}
                for model in labels:
                    if not isinstance(labels[model],dict):continue
                    for state,values in labels[model].items():
                        if not isinstance(values,list):continue
                        labels[model][state]=[[c,int(n),i,aliases.get(g,g),float(v)] for c,n,i,g,v in values if v is not None and np.isfinite(v)]
                available={s:{tuple(r[:4]) for r in values} for s,values in labels['pkai'].items()}
                for site in sites:
                    key=tuple(site[k] for k in ['chain','resnum','icode','group'])
                    ok=(key in available['AB'] and key in available[site['partner']] and key[3]!='ARG'
                        and site.get('w_burial') is not None and site.get('w_interface') is not None)
                    for mask in ['train_mask','eval_mask']:site[mask]=bool(site[mask] and ok)
                sides={c['chain']:c['side'] for c in row['chains']}
                real=json.loads((entry/'meta.json').read_text())['real_termini']
                graph,_=build(topology,sides,sites,labels,real,split,node_termini=(topology.nterm,topology.cterm))
            else:
                graph, _ = pg._pinder_one(runtime, cid, split)
        meta = None
    elif source == 'pkpdb':
        from pkabench.conformers import resolve
        from pkabench.pkpdb_pilot_refs import cif
        from pkabench.prep import CANONICAL
        entry = pg.source(runtime, pg.PKPDB + '/entries/' + cid)
        defects = pg.read(entry / 'defects.json')
        selected = [c['chain'] for c in defects['sequences']]
        path = pg.source(runtime, pg.PKPDB_STRUCTURES + '/' + cid[1:3] + '/' + cid + '.cif.gz')
        file, _ = resolve(cif(path), selected)
        label = pdbx.get_structure(file, model=1, altloc='occupancy', use_author_fields=False)
        author = pdbx.get_structure(file, model=1, altloc='occupancy', use_author_fields=True)
        if len(label) != len(author) or not np.array_equal(label.coord, author.coord):
            raise ValueError('Native label/author correspondence differs')
        atoms = label.copy(); atoms.res_id = author.res_id.copy(); atoms.ins_code = author.ins_code.copy()
        keep = np.isin(atoms.res_name, list(CANONICAL)) & np.isin(atoms.chain_id, selected) & ~np.isin(np.char.upper(atoms.element), ['H', 'D'])
        atoms = atoms[keep]
        graph, _ = pg._pkpdb_one(runtime, cid)
        topology, meta = None, None
    else:
        raise ValueError('Unknown native source')
    if atom_sha256(atoms) != row['native_context_sha256']:
        raise ValueError('Frozen native atom context differs: ' + uid)
    if source == 'sabdab' and not repaired:
        store = ProductionStore(native_root / 'graphs-v2/training/gqt-production-v2/sabdab/store-v2')
        try:
            graph = store.raw(cid)
        finally:
            store.close()
    if graph is None or len(graph['nodes']) != row['n_res']:
        raise ValueError('Native tensor count differs')
    starts = struc.get_residue_starts(atoms, add_exclusive_stop=True)
    residues, names, keys, sequences = [], [], [], {}
    for s, e in zip(starts[:-1], starts[1:]):
        a = atoms[s:e]; name = str(a.res_name[0]); chain = str(a.chain_id[0])
        r = {str(x.atom_name): np.array(x.coord) for x in a}
        if not {'N', 'CA', 'C'} <= r.keys():
            raise ValueError('Incomplete native backbone')
        r.setdefault('O', r['C'])
        residues.append(r); names.append(name)
        keys.append([chain, int(a.res_id[0]), str(a.ins_code[0]).strip()])
        sequences[chain] = sequences.get(chain, '') + ALPHABET[THREE_TO_INDEX[name]]
    if list(sequences) != [c['chain'] for c in row['chains']] or any(sequences[c['chain']] != c['sequence'] for c in row['chains']):
        raise ValueError('Native chain sequence/order differs from frozen census')
    chain_ids = {c['chain']: i for i, c in enumerate(row['chains'])}
    chain_index = np.asarray([chain_ids[k[0]] for k in keys], np.int32)
    backbone = np.asarray([[r[k] for k in ['N', 'CA', 'C', 'O']] for r in residues], np.float32)
    if not np.array_equal(np.argmax(graph['nodes'][:, :20], axis=1), np.asarray([THREE_TO_INDEX[n] for n in names])):
        raise ValueError('Graph and source residue types differ')
    if repaired:
        from jaxpropka.parameters import GROUPS
        actual=[[*keys[int(r)],GROUPS[int(g)]] for r,g in zip(graph['query_residue'],graph['query_group'])]
        expected=[[s['chain'],s['resnum'],s['icode'],s['group']] for s in extra.pop('native_query_sites')]
        if actual!=expected:raise ValueError('Repaired native queries do not map to source-position keys')
    return dict(graph=graph, backbone=backbone, chain_index=chain_index, residues=residues, names=names,
        keys=keys, structure_metadata=meta,**extra)
