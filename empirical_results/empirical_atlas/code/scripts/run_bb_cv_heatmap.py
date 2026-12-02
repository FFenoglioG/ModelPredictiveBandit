"""Freeze, preflight, calibrate and evaluate BB with N=2 fixed."""
from pathlib import Path
import argparse
import json
import os
import shutil
import sys
import time

for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[name]='1'
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from mpb.investigation.bb_cv_heatmap import freeze,verify_frozen,run_batch,calibrate,atomic_json


def main():
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['prepare','preflight','calibration','selection','evaluation'])
    p.add_argument('--output',default=str(ROOT/'results/bb_cv_heatmap/20261102_T20000'))
    p.add_argument('--workers',type=int,default=4)
    args=p.parse_args();out=Path(args.output).resolve()
    if args.mode=='prepare':
        cfg=freeze(ROOT,out);print(json.dumps(dict(environments=cfg['environment_count'],output=str(out))));return
    cfg=verify_frozen(ROOT,out)
    if args.mode=='preflight':
        run_batch(cfg,out,'smoke',1,100,args.workers)
        start=time.perf_counter();rows=run_batch(cfg,out,'benchmark',1,cfg['T'],args.workers)
        wall=time.perf_counter()-start
        # Conservative: evaluation charged the full nine-coefficient context cost.
        contexts=42*cfg['calibration_replications']+62*cfg['replications']
        estimate=1.5*wall/len(rows)*contexts
        size=sum(r['saved_bytes'] for r in rows)/len(rows)*contexts
        gate=dict(status='passed',benchmark_seconds=wall,
            conservative_total_seconds=estimate,conservative_raw_bytes=size,
            free_disk_bytes=shutil.disk_usage(out).free,workers=args.workers,
            replay_verified=all(r['replay_verified'] for r in rows),
            basis='One full-length nine-coefficient context per condition; evaluation needs only two coefficients and TS. 50% runtime margin.')
        if gate['free_disk_bytes']<size+2*1024**3:gate['status']='insufficient_disk'
        atomic_json(out/'preflight.json',gate);print(json.dumps(gate),flush=True)
    elif args.mode=='selection':
        print(json.dumps(calibrate(out,cfg)),flush=True)
    else:
        assert json.loads((out/'preflight.json').read_text())['status']=='passed'
        reps=cfg['calibration_replications'] if args.mode=='calibration' else cfg['replications']
        run_batch(cfg,out,args.mode,reps,cfg['T'],args.workers)
        verify_frozen(ROOT,out)
        if args.mode=='calibration':print(json.dumps(calibrate(out,cfg)),flush=True)


if __name__=='__main__':main()
