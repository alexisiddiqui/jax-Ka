"""Export native SAbDab biological sides for the unchanged pool-v5 PeSTo runner.

The only input adaptation is selecting the frozen SAbDab payload and treating
whole H+L as one side. Residue numbers are reversible graph-node indices, so
physical chains with overlapping author numbering cannot collide in PeSTo.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import io
import json
import os
from pathlib import Path
import zipfile

import numpy as np

from pkabench.runtime import atomic_json, digest, require_compute
from pkatrain.augmentation_store import AugmentationStore
from pkatrain.production_graphs import ProductionStore


def init(payload, aux):
    global PREPARED, AUX, GRAPH
    PREPARED = AugmentationStore(Path(payload) / 'prepared')
    AUX = AugmentationStore(aux)
    GRAPH = ProductionStore(Path(payload) / 'graphs/store-v2')


def one(row):
    from biotite.structure.io import pdb, pdbx
    from jaxpropka.topology import load_topology

    cid = row['id']
    frame = PREPARED.raw('sabdab:' + cid)
    meta = frame['metadata']['structure']
    auxiliary = AUX.raw(cid)
    a = auxiliary['arrays']
    assert auxiliary['metadata']['prepared_frame_sha256'] == PREPARED.by_id['sabdab:' + cid]['sha256']
    assert auxiliary['metadata']['native_coordinate_sha256'] == row['native_coordinate_sha256'] == meta['native_coordinate_sha256']
    assert auxiliary['metadata']['teacher_frame_sha256'] == row['teacher_frame_sha256']
    atoms = pdbx.get_structure(pdbx.CIFFile.read(io.StringIO(frame['arrays']['canonical_cif'].tobytes().decode())),
        model=1, altloc='occupancy', use_author_fields=True, include_bonds=True)
    topology = load_topology(atoms, gap_policy='cap', freeze_disulfides=True)
    graph = GRAPH.raw(cid)
    n = len(topology.keys)
    assert n == row['n'] == len(a['rsa']) == len(graph['nodes'])
    assert np.array_equal(topology.native_index, graph['nodes'][:, :20].argmax(1))
    assert np.array_equal(topology.chain_index, a['chain'])
    assert np.array_equal(np.asarray(topology.backbone).reshape(n, 12).astype(np.float32), a['backbone'][:, :12])
    side = np.asarray([{'A': 0, 'B': 1}[meta['side_by_chain'][k.chain]] for k in topology.keys], np.int8)
    assert np.array_equal(side, row['residue_side']) and np.array_equal(side, a['side'])
    assert set(side) == {0, 1}
    expected_free = graph['edge_mask'] & (side[:, None] == side[graph['neighbors']])
    assert np.array_equal(expected_free, graph['branch_edge_mask'][1])
    lookup = {(k.chain, k.number, k.insertion): i for i, k in enumerate(topology.keys)}
    assert len(lookup) == n
    heavy = atoms[(atoms.element != 'H') & (atoms.element != 'D') & ~atoms.hetero]
    nodes = np.asarray([lookup.get((str(c), int(r), str(i).strip()), -1)
        for c, r, i in zip(heavy.chain_id, heavy.res_id, heavy.ins_code)])
    heavy = heavy[nodes >= 0].copy()
    nodes = nodes[nodes >= 0]
    assert set(nodes) == set(range(n)), 'graph residue without exported heavy atoms'
    chains = {}
    for code, name in enumerate(('A', 'B')):
        selected = side[nodes] == code
        sub = heavy[selected].copy()
        sub.chain_id[:] = 'A'
        sub.res_id[:] = nodes[selected] + 1
        sub.ins_code[:] = ''
        out = pdb.PDBFile()
        out.set_structure(sub)
        stream = io.StringIO()
        out.write(stream)
        text = stream.getvalue()
        # Verify the actual serialized input, including PDB numbering limits.
        reread = pdb.PDBFile.read(io.StringIO(text)).get_structure(model=1)
        got = reread.res_id - 1
        assert set(got) == set(np.flatnonzero(side == code))
        assert np.array_equal(got, nodes[selected])
        assert np.allclose(reread.coord, sub.coord, atol=.00051, rtol=0)
        chains[name] = text
    info = dict(id=cid, split=row['split'], n=n, chains=['A', 'B'], code=side.tolist(),
        resnum=list(range(1, n + 1)), icode=[''] * n, missing=0,
        original_keys=[[k.chain, int(k.number), str(k.insertion)] for k in topology.keys],
        physical_chain=a['chain'].astype(int).tolist(),
        native_coordinate_sha256=row['native_coordinate_sha256'],
        teacher_frame_sha256=row['teacher_frame_sha256'],
        prepared_frame_sha256=PREPARED.by_id['sabdab:' + cid]['sha256'],
        convention='A=whole antibody H+L; B=whole antigen; each side predicted alone; PDB resnum=graph index+1',
        graph_order_asserted=True)
    return cid, chains, info


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--payload', required=True)
    ap.add_argument('--aux', required=True)
    ap.add_argument('--output', required=True)
    args = ap.parse_args()
    workers = min(7, int(os.environ.get('SLURM_CPUS_PER_TASK', '1')) - 1)
    require_compute(threads=workers + 1, allow_comp1400=True)
    rows = json.loads(Path(args.manifest).read_text())['records']
    rows = sorted((r for r in rows if r['split'] == 'val' or r['split'] == 'train' and r['min_fraction'] <= .5 + 1e-12), key=lambda r:r['id'])
    assert Counter(r['split'] for r in rows) == {'train': 2841, 'val': 573}
    dest = Path(args.output)
    if dest.exists(): raise FileExistsError(dest)
    part = dest.with_suffix('.partial')
    records = []
    with ProcessPoolExecutor(workers, initializer=init, initargs=(args.payload, args.aux)) as pool, \
            zipfile.ZipFile(part, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for number, (cid, chains, info) in enumerate(pool.map(one, rows, chunksize=2), 1):
            for name, text in chains.items(): archive.writestr(f'{cid}/{name}.pdb', text)
            archive.writestr(f'{cid}/residues.json', json.dumps(info))
            records.append(dict(id=cid, split=info['split'], n=info['n'], physical_chains=len(set(info['physical_chain'])),
                antibody_chains=len({k[0] for k,c in zip(info['original_keys'],info['code']) if c==0}),
                prepared_frame_sha256=info['prepared_frame_sha256'], graph_order_asserted=True))
            if number % 200 == 0: print(number, len(rows), flush=True)
    part.replace(dest)
    receipt = dict(passed=True, records=len(records), counts=dict(Counter(r['split'] for r in records)),
        sides=2 * len(records), whole_fv_records=sum(r['antibody_chains'] > 1 for r in records),
        missing_graph_residues=0, graph_order_assertions=len(records), failures=[],
        input_zip_sha256=digest(dest), bytes=dest.stat().st_size,
        manifest_sha256=digest(args.manifest), exporter_sha256=digest(__file__),
        payload_pins={name:digest(Path(args.payload)/name/'manifest.json') for name in ('prepared', 'teachers')},
        graph_verification_sha256=digest(Path(args.payload)/'graphs/store-v2/verification.json'),
        auxiliary_manifest_sha256=digest(Path(args.aux)/'manifest.json'), record_assertions=records)
    atomic_json(dest.parent/'export-verification.json', receipt)
    print(json.dumps({k:v for k,v in receipt.items() if k!='record_assertions'}), flush=True)


if __name__ == '__main__': main()
