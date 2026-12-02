"""Append independent paired replications to the four frozen atlas evaluations.

No calibration or environment generation is repeated. Historical raw blocks are
hard-linked, with new receipts retaining the original receipt and protocol hashes.
"""
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import copy
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import time

import numpy as np

from mpb.investigation.nig_article_study import ROOT, atomic_json, digest, fingerprint
from mpb.investigation.nig_joint_tuning import receipt_read, receipt_write

OUT = ROOT / 'empirical_study/NIG/NIG_10_20/results/nig_multiarm_extension/20261120_R1024'
SOURCES = {
    'unrestricted': ROOT/'results/nig_appendix_multiarm/20261108_unfiltered',
    'restricted10': ROOT/'results/nig_quieter_optimum/20261106_M10_E10_R256_T200000_G20_c1p0_quieter_optimum',
    'restricted20': ROOT/'results/nig_quieter_optimum_20arms_confirmation/20261109_M20_E30_R256_T200000',
}


def original(key):
    return SOURCES[key]/'holdout' if key == 'unrestricted' else SOURCES[key]


def folder(key, out=OUT):
    return Path(out)/key/'holdout' if key == 'unrestricted' else Path(out)/key


def load(path):
    return json.loads(Path(path).read_text())


def record(path, value):
    if Path(path).exists():
        assert load(path) == value, path
    else:
        atomic_json(path, value)


def prepare(out=OUT):
    out = Path(out)
    for key, source in SOURCES.items():
        target = out/key
        target.mkdir(parents=True, exist_ok=True)
        manifest = load(source/'source_manifest.json')
        for rel, sha in manifest.items():
            assert digest(ROOT/rel) == sha, rel
            assert digest(source/'source_snapshot'/rel) == sha, rel
        for name in ['native', 'source_snapshot']:
            if not (target/name).exists():
                shutil.copytree(source/name, target/name)
        for name in ['source_manifest.json', 'runtime.json']:
            shutil.copy2(source/name, target/name)
        parent = load(source/'protocol.json')
        assert fingerprint(manifest) == parent['source_sha256']
        assert digest(target/'native/nig.dylib') == parent['library_sha256']
        old = load(original(key)/'protocol.json')
        cfg = copy.deepcopy(old)
        assert cfg['evaluation']['replications'] == 256 and cfg['T'] == 200000
        cfg['evaluation']['replications'] = 1024
        # In the holdout protocol calibration is a historical placeholder, not
        # a new calibration stage. Its values and frozen selection are retained.
        cfg['replication_extension'] = dict(
            date='2026-11-20', original=str(original(key).relative_to(ROOT)),
            original_protocol_sha256=digest(original(key)/'protocol.json'),
            historical_replications=[0,255], additional_replications=[256,1023],
            target=1024, changes='Replication count only; no policy, prior, environment, T, N, warm-up, solver or seed-law change.',
            benchmark='Separate smoke/benchmark namespaces; historical evaluation replay required before dispatch.')
        dest = folder(key, out)
        dest.mkdir(parents=True, exist_ok=True)
        if key == 'unrestricted':
            root_cfg = copy.deepcopy(parent)
            root_cfg['holdout']['replications'] = 1024
            root_cfg['replication_extension'] = cfg['replication_extension']
            record(target/'protocol.json', root_cfg)
            record(target/'source_snapshot/extension_protocol.json', root_cfg)
            if not (dest/'native').exists():
                shutil.copytree(target/'native', dest/'native')
        record(dest/'protocol.json', cfg)
        if key != 'unrestricted':
            # Preserve historical snapshot/protocol.json verbatim as provenance.
            record(target/'source_snapshot/extension_protocol.json', cfg)
        if (original(key)/'selection.json').exists():
            choice = load(original(key)/'selection.json')
            choice['protocol_sha256'] = fingerprint(cfg)
            choice['inherited_selection_sha256'] = digest(original(key)/'selection.json')
            record(dest/'selection.json', choice)
    record(out/'extension_source_manifest.json', {
        str(p.relative_to(ROOT)):digest(p) for p in [Path(__file__), ROOT/'scripts/extend_nig_multiarm.py']})
    return {key:load(folder(key,out)/'protocol.json') for key in SOURCES}


def runner(key):
    if key == 'unrestricted':
        from mpb.investigation.nig_random_tuning import run_block
    elif key == 'restricted10':
        from mpb.investigation.nig_random_environments import run_block
    else:
        from mpb.investigation.nig_quieter_optimum_20arms import run_block
    return run_block


def work(job):
    key, payload = job
    return key, runner(key)(payload)


def merge(key, cfg, out=OUT):
    source, dest = original(key), folder(key,out)
    rows = []
    for env in cfg['environments']:
        offset = 0
        for path in sorted((source/'evaluation/raw'/env['id']).glob('*.json.gz')):
            old = receipt_read(path)
            raw = source/old['raw']
            assert old['protocol_sha256'] == fingerprint(load(source/'protocol.json'))
            assert old['raw_sha256'] == digest(raw)
            assert old['first_replication'] == offset and old['T'] == cfg['T']
            with np.load(raw,allow_pickle=False) as z:
                np.testing.assert_array_equal(z['replication_ids'],np.arange(offset,offset+old['replications']))
            target = dest/old['raw']
            target.parent.mkdir(parents=True,exist_ok=True)
            if not target.exists():
                os.link(raw.resolve(), target)
            assert digest(target) == old['raw_sha256']
            row = copy.deepcopy(old)
            row.update(protocol_sha256=fingerprint(cfg), inheritance=dict(
                original_raw=str(raw.relative_to(ROOT)), original_receipt=str(path.relative_to(ROOT)),
                original_receipt_sha256=digest(path), original_protocol_sha256=old['protocol_sha256'],
                raw_bytes_unchanged=True))
            if 'selection_sha256' in row:
                row['inheritance']['original_selection_sha256'] = row['selection_sha256']
                row['selection_sha256'] = digest(dest/'selection.json')
            receipt = target.with_suffix('.json.gz')
            if receipt.exists():
                assert receipt_read(receipt) == row
            else:
                receipt_write(receipt,row)
            rows.append(row)
            offset += old['replications']
        assert offset == 256, (key,env['id'],offset)
    record(dest/'historical_merge.json',dict(
        blocks=len(rows), pairs=256*len(cfg['environments']),
        all_original_raw_sha256_preserved=True, source_protocol_sha256=digest(source/'protocol.json'),
        protocol_sha256=fingerprint(cfg)))
    return rows


def benchmark(configs, out=OUT):
    gate = Path(out)/'benchmark.json'
    if gate.exists():
        result = load(gate)
        assert result['passed']
        return result
    records = []
    for key,cfg in configs.items():
        dest = folder(key,out)
        # Smoke and full-T tests keep policy choices, environments and seeds.
        groups = sorted({env['M'] for env in cfg['environments']})
        for arms in groups:
            envs = sorted([e for e in cfg['environments'] if e['M']==arms],
                          key=lambda e: e.get('top_gap', sorted(e['theta'])[-1]-sorted(e['theta'])[-2]))
            chosen = [envs[0], envs[len(envs)//2]]
            smoke = runner(key)((cfg,str(dest),'smoke',chosen[0]['id'],0,1,2000))
            assert smoke['replications'] == 1
            for env in chosen:
                row = runner(key)((cfg,str(dest),'benchmark',env['id'],0,2,cfg['T']))
                records.append(dict(study=key,M=arms,environment=env['id'],
                    seconds_per_pair=row['total_seconds']/2,bytes_per_pair=row['saved_bytes']/2))
        # Deterministic historical evaluation replay, outside the merged path.
        replay = dest/'historical_replay'
        replay.mkdir(exist_ok=True)
        if not (replay/'native').exists():
            shutil.copytree(dest/'native',replay/'native')
        if (dest/'selection.json').exists():
            shutil.copy2(dest/'selection.json',replay/'selection.json')
        for arms in groups:
            env = next(e for e in cfg['environments'] if e['M']==arms)
            fresh = runner(key)((cfg,str(replay),'evaluation',env['id'],0,1,cfg['T']))
            old = original(key)/'evaluation/raw'/env['id']/'0000.npz'
            with np.load(replay/fresh['raw'],allow_pickle=False) as a, np.load(old,allow_pickle=False) as b:
                assert set(a.files) == set(b.files)
                for name in a.files:
                    if name.endswith(('decision_seconds','simulation_seconds')):
                        continue
                    expected = b[name] if name == 'observations' else b[name][:1]
                    np.testing.assert_array_equal(a[name],expected,err_msg=f'{key}: {name}')
            old_recipe = receipt_read(old.with_suffix('.json.gz'))['recipes'][0]
            assert fresh['recipes'][0] == old_recipe
    worker_seconds=0.; size=0.
    for key,cfg in configs.items():
        for arms in sorted({e['M'] for e in cfg['environments']}):
            rows = [r for r in records if r['study']==key and r['M']==arms]
            n = sum(e['M']==arms for e in cfg['environments'])*768
            worker_seconds += n*np.mean([r['seconds_per_pair'] for r in rows])
            size += n*np.mean([r['bytes_per_pair'] for r in rows])
    free = shutil.disk_usage(out).free
    result = dict(passed=True, historical_replay_exact=True,
        records=records,estimated_worker_seconds=worker_seconds,
        estimated_additional_bytes=size,free_bytes=free,
        disk_margin_bytes=free-size, smoke_T=2000,benchmark_T=200000,
        new_pairs=67584, historical_pairs=22528, merged_pairs=90112)
    assert free > size*1.08+1024**3, result
    atomic_json(gate,result)
    return result


def progress(configs, out, status, workers, started, new_seconds=0):
    groups = {}
    for key,cfg in configs.items():
        dest = folder(key,out)
        receipts = [receipt_read(p) for p in (dest/'evaluation/raw').glob('*/*.json.gz')]
        done = sum(r['replications'] for r in receipts)
        target = len(cfg['environments'])*1024
        row = dict(status='complete' if done==target else status,completed=done,total=target,
            replications_per_environment=1024,additional_replications_per_environment=768,
            inherited_pairs=len(cfg['environments'])*256,blocks=len(receipts),max_workers=workers,
            elapsed_seconds=time.monotonic()-started,saved_bytes=sum(r['saved_bytes'] for r in receipts))
        atomic_json(dest/'evaluation/progress.json',row)
        groups[key]=row
    row = dict(status=status,groups=groups,completed=sum(x['completed'] for x in groups.values()),
        total=90112,elapsed_seconds=time.monotonic()-started,workers=workers)
    atomic_json(Path(out)/'progress.json',row)
    return row


def run(workers=4, benchmark_only=False, out=OUT):
    out=Path(out)
    configs=prepare(out)
    for key,cfg in configs.items():
        merge(key,cfg,out)
    result=benchmark(configs,out)
    print(json.dumps(dict(event='benchmark_passed',**result)),flush=True)
    if benchmark_only:
        return result
    # Evaluation IDs and seeds are fixed before outcomes, with no selection.
    jobs=[]
    for key,cfg in configs.items():
        dest=folder(key,out)
        for first in range(256,1024,8):
            for env in cfg['environments']:
                path=dest/'evaluation/raw'/env['id']/f'{first:04d}.json.gz'
                if path.exists():
                    receipt=receipt_read(path)
                    assert receipt['protocol_sha256']==fingerprint(cfg)
                    assert digest(dest/receipt['raw'])==receipt['raw_sha256']
                    continue
                jobs.append((key,(cfg,str(dest),'evaluation',env['id'],first,8,cfg['T'])))
    started=time.monotonic();last=started;iterator=iter(jobs)
    progress(configs,out,'running',workers,started)
    with ProcessPoolExecutor(workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        pending={pool.submit(work,next(iterator)) for _ in range(min(workers,len(jobs)))}
        while pending:
            done,pending=wait(pending,timeout=30,return_when=FIRST_COMPLETED)
            for future in done:
                key,row=future.result()
                job=next(iterator,None)
                if job is not None:
                    if shutil.disk_usage(out).free < 1100*1024**2:
                        raise RuntimeError('Disk reserve reached; completed blocks remain resumable.')
                    pending.add(pool.submit(work,job))
            if time.monotonic()-last > 60:
                row=progress(configs,out,'running',workers,started)
                print(json.dumps(dict(event='progress',**row)),flush=True)
                last=time.monotonic()
    row=progress(configs,out,'complete',workers,started)
    assert row['completed']==row['total']
    print(json.dumps(dict(event='simulation_complete',**row)),flush=True)
    return row
