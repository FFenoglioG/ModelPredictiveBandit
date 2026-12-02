import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:os.environ[key]='1'
from pathlib import Path
import argparse
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from mpb.investigation.bb_bad_prior_pilot import DEFAULT,ROOT,freeze,preflight,batch,verify

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['freeze','preflight','run']);p.add_argument('--workers',type=int,default=4)
    args=p.parse_args()
    cfg=freeze() if args.mode=='freeze' else verify(ROOT,DEFAULT)
    if args.mode=='preflight':preflight(cfg,DEFAULT,args.workers)
    if args.mode=='run':
        import json
        assert json.loads((DEFAULT/'preflight.json').read_text())['status']=='passed'
        batch(cfg,DEFAULT,'evaluation',cfg['replications'],cfg['T'],args.workers)

