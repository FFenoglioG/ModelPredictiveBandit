"""Run/resume the fixed-tuning N2/N5/TS study and its saved-result report."""
import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/nig-depth5-grid81-mpl')
os.environ.setdefault('MPLBACKEND','Agg')
import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time
from mpb.investigation.nig_article_study import ROOT,atomic_json
from mpb.investigation.nig_depth5_grid81 import DEFAULT,freeze,verify,preflight,batch


def run(out,workers):
    out.mkdir(parents=True,exist_ok=True)
    with (out/'campaign.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        cfg=freeze(out);state=dict(status='running',pid=os.getpid(),workers=workers,started_at=time.time());assertion=None
        def phase(name):
            verify(out);state.update(phase=name,updated_at=time.time());atomic_json(out/'campaign.json',state);print(json.dumps(state),flush=True)
        try:
            if sys.platform=='darwin':assertion=subprocess.Popen(['/usr/bin/caffeinate','-i','-w',str(os.getpid())],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            phase('preflight');p=out/'preflight.json';gate=json.loads(p.read_text()) if p.exists() else preflight(cfg,out,workers)
            print(json.dumps(gate),flush=True)
            if gate['status']!='passed':raise RuntimeError('Resource preflight failed; preserve files and free space before resuming.')
            phase('evaluation');p=out/'evaluation/progress.json';progress=json.loads(p.read_text()) if p.exists() else {}
            expected=len(cfg['evaluation_ids'])*cfg['evaluation']['replications']
            if progress.get('status')!='complete' or progress.get('completed')!=expected:
                batch(cfg,out,'evaluation',cfg['evaluation']['replications'],cfg['T'],workers)
            phase('analysis')
            from mpb.investigation.nig_depth5_grid81_report import report
            result=report(out,workers)
            phase('execute_notebook')
            subprocess.run([sys.executable,str(ROOT/'scripts/report_nig_grid81_retuning.py'),'--execute-only','--output',str(out)],check=True)
            state.update(status='complete',phase='complete',completed_at=time.time(),report=result,
                         notebook=json.loads((out/'analysis/notebook_execution.json').read_text()))
        except BaseException as error:
            state.update(status='failed',error=repr(error),updated_at=time.time());raise
        finally:
            if assertion is not None:assertion.terminate();assertion.wait()
            atomic_json(out/'campaign.json',state)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['prepare','preflight','run','status'])
    p.add_argument('--output',type=Path,default=DEFAULT);p.add_argument('--workers',type=int,default=6);p.add_argument('--detach',action='store_true')
    a=p.parse_args();out=a.output.resolve()
    if a.mode=='status':
        for path in [out/'campaign.json',out/'preflight.json',*sorted(out.glob('*/progress.json'))]:
            if path.exists():print(path.relative_to(out),path.read_text())
    elif a.detach:
        assert a.mode=='run';out.mkdir(parents=True,exist_ok=True)
        with (out/'runner.log').open('a') as log:
            child=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'run','--output',str(out),'--workers',str(a.workers)],
                cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
        print(json.dumps(dict(pid=child.pid,output=str(out))),flush=True)
    elif a.mode=='run':run(out,a.workers)
    elif a.mode=='preflight':print(preflight(freeze(out),out,a.workers),flush=True)
    else:print(json.dumps(dict(output=str(out),protocol=freeze(out)['schema'])),flush=True)
