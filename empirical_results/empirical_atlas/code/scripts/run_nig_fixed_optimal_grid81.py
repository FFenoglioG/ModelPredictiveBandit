"""Resume-safe full pipeline for the approved fixed-optimal NIG study."""
import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS']:
    os.environ[key]='1'
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/nig-fixed-optimal-grid81-mpl')
os.environ.setdefault('MPLBACKEND','Agg')

import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time

from mpb.investigation.nig_article_study import ROOT,atomic_json,fingerprint,verify_frozen
from mpb.investigation.nig_fixed_optimal_grid81 import DEFAULT,freeze,preflight,batch,calibration_ranking,select,measured_gate


def run(out,workers):
    out.mkdir(parents=True,exist_ok=True)
    with (out/'campaign.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        cfg=freeze(out);state=dict(status='running',pid=os.getpid(),started_at=time.time(),workers=workers)
        assertion=None
        def phase(name):
            state.update(phase=name,updated_at=time.time());atomic_json(out/'campaign.json',state)
            print(json.dumps(state),flush=True)
            verify_frozen(out)
        def done(name):
            p=out/name/'progress.json'
            if not p.exists(): return False
            progress=json.loads(p.read_text());expected=len(cfg['evaluation_ids'])*cfg[name]['replications']
            return progress['status']=='complete' and progress['completed']==progress['total']==expected
        def gate(g):
            print(json.dumps(g),flush=True)
            if g['status']!='passed': raise RuntimeError('Measured storage gate failed; preserve outputs and free space before resuming.')
        try:
            if sys.platform=='darwin':
                assertion=subprocess.Popen(['/usr/bin/caffeinate','-i','-w',str(os.getpid())],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            phase('preflight')
            path=out/'preflight.json'
            gate(json.loads(path.read_text()) if path.exists() else preflight(cfg,out,workers))
            specs=cfg['screen']['candidates']
            phase('screen')
            if not done('screen'): batch(cfg,out,'screen',cfg['screen']['replications'],cfg['T'],workers,specs)
            calibration_ranking(cfg,out,'screen')
            atomic_json(out/'shortlist.json',dict(candidates=specs,rule='All 15 retained, independent of screening results.',protocol_sha256=fingerprint(cfg)))
            phase('refine')
            if not done('refine'):
                gate(measured_gate(cfg,out,'refine',specs,workers))
                batch(cfg,out,'refine',cfg['refine']['replications'],cfg['T'],workers,specs)
            phase('freeze_selection');selection=select(cfg,out)
            print(json.dumps(dict(selected=selection['selected'],evaluation_policies=selection['evaluation_specs'])),flush=True)
            phase('evaluation')
            if not done('evaluation'):
                gate(measured_gate(cfg,out,'evaluation',selection['evaluation_specs'],workers))
                batch(cfg,out,'evaluation',cfg['evaluation']['replications'],cfg['T'],workers,selection['evaluation_specs'])
            phase('analysis')
            from mpb.investigation.nig_fixed_optimal_grid81_report import report
            result=report(out,workers)
            phase('execute_notebook')
            subprocess.run([sys.executable,str(ROOT/'scripts/report_nig_grid81_retuning.py'),'--execute-only','--output',str(out)],check=True)
            execution=json.loads((out/'analysis/notebook_execution.json').read_text())
            state.update(status='complete',phase='complete',completed_at=time.time(),report=result,notebook=execution)
        except BaseException as error:
            state.update(status='failed',error=repr(error),updated_at=time.time());raise
        finally:
            if assertion is not None: assertion.terminate();assertion.wait()
            atomic_json(out/'campaign.json',state)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['prepare','preflight','run','status'])
    p.add_argument('--output',type=Path,default=DEFAULT);p.add_argument('--workers',type=int,default=6);p.add_argument('--detach',action='store_true')
    a=p.parse_args();out=a.output.resolve()
    if a.mode=='status':
        for path in [out/'campaign.json',out/'preflight.json',*sorted(out.glob('*/progress.json'))]:
            if path.exists(): print(path.relative_to(out),path.read_text())
    elif a.detach:
        assert a.mode=='run';out.mkdir(parents=True,exist_ok=True)
        with (out/'runner.log').open('a') as log:
            process=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'run','--output',str(out),'--workers',str(a.workers)],
                cwd=Path(__file__).resolve().parents[1],stdout=log,stderr=subprocess.STDOUT,start_new_session=True,stdin=subprocess.DEVNULL)
        print(json.dumps(dict(pid=process.pid,output=str(out),log=str(out/'runner.log'))),flush=True)
    elif a.mode=='run': run(out,a.workers)
    elif a.mode=='preflight': print(preflight(freeze(out),out,a.workers),flush=True)
    else: print(json.dumps(dict(output=str(out),protocol=freeze(out)['schema'])),flush=True)
