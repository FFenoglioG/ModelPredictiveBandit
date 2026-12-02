"""Fresh 1,024-pair evaluation of the three frozen NIG extension grids."""
from copy import deepcopy
from pathlib import Path
import json,platform,shutil
import numpy as np
from mpb.investigation.nig_exploration_extensions import (
    ROOT,BASE as PILOT,STUDIES,verify,batch,preflight,compile_backend,atomic_json,digest,fingerprint,specs,make_bank)

BASE=ROOT/'empirical_study/NIG/NIG_exploration_extensions/results/nig_exploration_extensions/20261116_T20000_R1024_fresh'


def design(study):
    old=json.loads((PILOT/study/'protocol.json').read_text());cfg=deepcopy(old);i=STUDIES.index(study)
    cfg.update(schema='nig-exploration-extensions-confirmation-v1',replications=1024,
        classification='Fresh evaluation of all three previously explored grids. All environments, algorithms and tuning unchanged; no pilot seeds pooled. Pointwise inference, not a simultaneous claim across the full grid.',
        pilot_protocol_sha256=digest(PILOT/study/'protocol.json'),pilot_path=str((PILOT/study).resolve()),
        source_sha256='development',library_sha256='development')
    cfg['randomness']['seed_base']=2026111696+i
    cfg['inference'].update(bootstrap_seed=2026111710+i,
        caveats='1,024 fresh paired replications per condition, one gap and one absolute mean-error magnitude. Pilot-informed study questions; coefficients and the complete evaluation grid fixed before fresh evaluation. Pointwise intervals, no joint confidence claim. No population frequency of prior errors assumed.')
    cfg['publication_plan']=dict(figures=2,
        figure_1='All 18 variance-prior conditions: mean regret, two mean patterns by three alpha values, variance expectation on x-axis.',
        figure_2='Floor sweep: equal-weight mean regret over the two prespecified variance-prior profiles, averaged within replicate before inference, showing both mean patterns at each kappa. Noise assignment: all 10 conditions, mean regret and late-failure probabilities. Full disaggregated floor results remain in the diagnostic report.',
        inference='No algorithm selection from evaluation outcomes. Three short manuscript subsubsections plus common setup, using programmatically generated values.')
    assert cfg['environments']==old['environments'] and cfg['policies']==old['policies']
    assert cfg['randomness']['seed_base']!=old['randomness']['seed_base']
    return cfg


def freeze(study):
    out=BASE/study
    if (out/'protocol.json').exists():return verify(out)
    cfg=design(study);out.mkdir(parents=True,exist_ok=True)
    old_manifest=json.loads((PILOT/study/'source_manifest.json').read_text())
    # Preserve the complete prior provenance plus the fresh-evaluation wrapper.
    paths=list(old_manifest)+['src/mpb/investigation/nig_extensions_confirmation.py',
        'scripts/run_nig_extensions_confirmation.py','tests/nig/test_extensions_confirmation.py',
        'src/mpb/investigation/nig_extensions_report.py','src/mpb/investigation/nig_sufficient_prior_report.py']
    manifest={}
    for rel in paths:
        source=ROOT/rel
        if rel.startswith('src/mpb/nig/'):
            assert digest(source)==old_manifest[rel],f'Canonical implementation changed: {rel}'
        target=out/'source_snapshot'/rel;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(source,target);manifest[rel]=digest(target)
    for name in ['template_paper.tex','formulation_proof.tex']:
        source=PILOT/study/'source_snapshot'/name
        shutil.copy2(source,out/'source_snapshot'/name)
        assert digest(source)==cfg[name+'_sha256']
    command=compile_backend(out/'nig.dylib')
    cfg.update(source_sha256=fingerprint(manifest),library_sha256=digest(out/'nig.dylib'))
    atomic_json(out/'source_manifest.json',manifest)
    for p in [out/'protocol.json',out/'source_snapshot/protocol.json',ROOT/'configs/nig_exploration_extensions/20261116_R1024_fresh'/f'{study}.json']:
        atomic_json(p,cfg)
    atomic_json(out/'runtime.json',dict(python=platform.python_version(),numpy=np.__version__,platform=platform.platform(),compile_command=command))
    return cfg
