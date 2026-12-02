"""Freeze, smoke-test, evaluate, and report the authorized twenty-arm, ten-environment study."""
import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:os.environ[key]='1'
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/nig-quieter-optimum-20arms-mpl')
import argparse
import fcntl
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from mpb.investigation.nig_quieter_optimum_20arms import DEFAULT,freeze,preflight,batch
from mpb.investigation.nig_article_study import atomic_json,fingerprint,verify_frozen


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','preflight','run','report'])
    p.add_argument('--output',type=Path,default=DEFAULT);p.add_argument('--max-workers',type=int,default=4)
    args=p.parse_args()
    if not 1<=args.max_workers<=4:p.error('Use one to four single-threaded workers.')
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    with (out/'campaign.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        cfg=freeze(out) if args.mode in ['prepare','run'] else verify_frozen(out)
        if args.mode=='prepare':print(json.dumps(dict(output=str(out),environments=len(cfg['environments']),G=cfg['G'])),flush=True);sys.exit(0)
        if args.mode=='report':
            from mpb.investigation.nig_quieter_optimum_20arms_report import report
            print(json.dumps(report(out)),flush=True);sys.exit(0)
        state=dict(status='running',pid=os.getpid(),started_epoch=time.time(),max_workers=args.max_workers)
        awake=None
        def phase(name):
            verify_frozen(out);state.update(phase=name,updated_epoch=time.time());atomic_json(out/'campaign.json',state);print(json.dumps(state),flush=True)
        try:
            os.nice(10);awake=subprocess.Popen(['/usr/bin/caffeinate','-i','-w',str(os.getpid())])
            phase('preflight')
            gate=json.loads((out/'preflight.json').read_text()) if (out/'preflight.json').exists() else preflight(cfg,out,args.max_workers)
            assert gate['status']=='passed' and gate['protocol_sha256']==fingerprint(cfg),gate
            print(json.dumps(dict(event='preflight',**gate)),flush=True)
            if args.mode=='run':
                assert shutil.disk_usage(out).free>gate['estimated_raw_and_receipt_bytes']+gate['analysis_and_disk_reserve_bytes'],'Storage admission failed; preserve outputs.'
                phase('evaluation')
                batch(cfg,out,'evaluation',cfg['evaluation']['replications'],cfg['T'],args.max_workers)
                phase('analysis')
                from mpb.investigation.nig_quieter_optimum_20arms_report import report
                result=report(out)
                state.update(status='complete',phase='complete',completed_epoch=time.time(),summary=result)
            else:state.update(status='preflight_passed',phase='preflight_passed')
        except BaseException as error:
            state.update(status='failed',error=repr(error),updated_epoch=time.time());raise
        finally:
            atomic_json(out/'campaign.json',state)
            if awake is not None:awake.terminate();awake.wait()
