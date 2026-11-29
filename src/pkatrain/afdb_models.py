"""Bounded AFDB retrieval into the existing packed, immutable cache format."""
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import re
import time
import threading
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlparse
from urllib.request import Request, urlopen
import zipfile

import numpy as np

from .augmentation_store import ReleaseWriter, AugmentationStore
from pkabench.runtime import atomic_json, digest

REQUEST_SPACING_S = .5
_RATE_LOCK = threading.Lock()
_NEXT_REQUEST = 0.


def _get(url):
    global _NEXT_REQUEST
    if urlparse(url).scheme != 'https' or urlparse(url).hostname != 'alphafold.ebi.ac.uk':
        raise ValueError('Unexpected AFDB source URL')
    error = None
    for attempt in range(4):
        with _RATE_LOCK:
            delay=max(0.,_NEXT_REQUEST-time.monotonic())
            while delay:
                time.sleep(min(delay,30.))
                delay=max(0.,_NEXT_REQUEST-time.monotonic())
            _NEXT_REQUEST=time.monotonic()+REQUEST_SPACING_S
        try:
            with urlopen(Request(url, headers={'User-Agent': 'jax-Ka-AFDB-pilot/1'}), timeout=30) as response:
                data = response.read(64 * 1024**2 + 1)
            if len(data) > 64 * 1024**2: raise ValueError('AF model exceeds bounded fetch size')
            return data
        except HTTPError as exc:
            if exc.code == 404: raise
            error = exc
            if exc.code==429:
                try:delay=float(exc.headers.get('Retry-After',5*2**attempt))
                except (TypeError,ValueError):delay=5*2**attempt
                with _RATE_LOCK:_NEXT_REQUEST=max(_NEXT_REQUEST,time.monotonic()+max(delay,1.))
        except (URLError, TimeoutError) as exc:
            error = exc
    raise error


def retrieve(accession, legacy, archives):
    started = time.monotonic()
    receipt = dict(accession=accession, status='unassessed', cache_hit=False)
    try:
        if not re.fullmatch(r'[A-Za-z0-9-]+', accession): raise ValueError('Invalid accession')
        if legacy and legacy.get('status') == 'ok' and legacy.get('zip') in archives:
            with zipfile.ZipFile(archives[legacy['zip']]) as archive:
                candidates = [n for n in archive.namelist() if n == legacy['file'] or n.endswith('/' + legacy['file'])]
                if len(candidates) != 1: raise ValueError('Legacy model member is ambiguous')
                data = archive.read(candidates[0])
            version = int(legacy['version']); filename = legacy['file']
            receipt.update(cache_hit=True, legacy_archive_sha256=None,
                source='historical_afdb_archive', member=candidates[0], prediction_tool=legacy.get('tool',''))
        else:
            result = json.loads(_get('https://alphafold.ebi.ac.uk/api/prediction/' + quote(accession, safe='')))
            if not isinstance(result, list): raise ValueError('Unexpected AFDB catalogue response')
            choices = [r for r in result if r.get('uniprotAccession') == accession and r.get('cifUrl')]
            canonical=[r for r in choices if re.fullmatch('AF-'+re.escape(accession)+r'-F\d+',r.get('entryId',''))]
            # Canonical UniProt models precede community submissions. Preserve
            # multi-fragment ambiguity rather than silently choosing a domain.
            if canonical:choices=list({r['cifUrl']:r for r in canonical}.values())
            if not choices:
                return receipt | dict(status='confirmed_absent', reason='no_exact_accession_entry', wall_s=time.monotonic()-started), None
            if len(choices) != 1:
                return receipt | dict(status='multiple_models_require_fragment_mapping', catalogue_candidates=choices,wall_s=time.monotonic()-started), None
            url = choices[0]['cifUrl']; filename = url.rsplit('/', 1)[-1]
            receipt['catalogue_entry_found'] = True
            data = _get(url)
            match = re.search(r'-model_v(\d+)\.cif$', filename)
            if match is None: raise ValueError('Unversioned AF coordinate URL')
            version = int(match[1]); receipt.update(source_url=url, catalogue=choices[0], source='afdb_api')
        fragment = re.search(r'-F(\d+)-model', filename)
        entry_id=filename.rsplit('-model_v',1)[0]
        if not re.fullmatch(r'AF-[A-Za-z0-9-]+',entry_id):raise ValueError('Invalid prediction entry identity')
        donor_id=f'afdb:{accession}:F{fragment[1]}:v{version}' if fragment else f'afdb-community:{entry_id}:v{version}:uniprot:{accession}'
        receipt.update(status='available', model_sha256=hashlib.sha256(data).hexdigest(), model_version=version,
            donor_id=donor_id,model_entry_id=entry_id,model_origin='canonical_afdb' if fragment else 'community_prediction',bytes=len(data))
        return receipt | dict(wall_s=time.monotonic()-started), data
    except HTTPError as exc:
        return receipt | dict(status='confirmed_absent' if exc.code == 404 and not receipt.get('catalogue_entry_found') else 'fetch_error', reason='http_' + str(exc.code), wall_s=time.monotonic()-started), None
    except Exception as exc:
        return receipt | dict(status='fetch_error', reason=type(exc).__name__ + ':' + str(exc)[:200], wall_s=time.monotonic()-started), None


def build_cache(accessions, output, *, legacy_manifest, archives, workers=4, prior_caches=()):
    """Only the explicitly selected donor inventory is fetched; resumable."""
    accessions = sorted(set(accessions)); output = Path(output)
    with Path(legacy_manifest).open() as stream:
        legacy = {r['accession']: r for r in csv.DictReader(stream, delimiter='\t')}
    provenance = dict(kind='afdb-donor-cache-v1', accessions=accessions,
        legacy_manifest_sha256=digest(legacy_manifest), archives={k: digest(p) for k, p in archives.items()},
        prior_caches={str(p):digest(Path(p)/'manifest.json') for p in prior_caches},request_spacing_s=REQUEST_SPACING_S)
    if (output / 'manifest.json').exists():
        with AugmentationStore(output) as store:
            if store.manifest['provenance'] != provenance: raise ValueError('AF cache provenance differs')
            store.verify_files()
            return store.manifest
    started = time.monotonic()
    priors=[AugmentationStore(p) for p in prior_caches]
    with ReleaseWriter(output, provenance, zstd_level=1) as writer:
        todo = [a for a in accessions if a not in writer.ids]
        def task(acc):
            t=time.monotonic()
            for store in priors:
                if acc not in store.by_id:continue
                old=store.raw(acc)
                if old['metadata']['status'] in {'available','confirmed_absent'}:
                    meta=dict(old['metadata'],cache_hit=True,reused_from_manifest_sha256=digest(store.path/'manifest.json'),wall_s=time.monotonic()-t)
                    return meta,old['arrays']['cif'].tobytes() if 'cif' in old['arrays'] else None
            return retrieve(acc, legacy.get(acc), archives)
        with ThreadPoolExecutor(workers) as pool:
            # Bounded batches prevent a long queue retaining every fetched CIF.
            for start in range(0, len(todo), max(workers*2, 1)):
                for receipt, data in pool.map(task, todo[start:start+workers*2]):
                    arrays = {} if data is None else {'cif': np.frombuffer(data, np.uint8)}
                    writer.add(receipt['accession'], receipt, arrays, summary={k: receipt[k] for k in ['status', 'cache_hit', 'wall_s']})
                writer.checkpoint()
                atomic_json(output / 'progress.json', dict(records=len(writer.ids), total=len(accessions), wall_s=time.monotonic()-started))
        result = writer.finish(expected_ids=accessions)
    for store in priors:store.close()
    return result
