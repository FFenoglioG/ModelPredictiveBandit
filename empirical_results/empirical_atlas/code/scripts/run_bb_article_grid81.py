"""Run the BB article resolution extension using frozen original policies."""
import argparse
import json
import os
from pathlib import Path
import sys

for name in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:
    os.environ[name]='1'
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from mpb.investigation.bb_article_grid81 import DEFAULT, freeze, verify, preflight, evaluate


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['prepare','preflight','evaluation'])
    p.add_argument('--output',type=Path,default=ROOT/DEFAULT)
    p.add_argument('--workers',type=int,default=4)
    args=p.parse_args()
    assert 1<=args.workers<=8
    if args.mode=='prepare':
        cfg=freeze(ROOT,args.output)
        print(json.dumps(dict(output=str(args.output),cells=81,new_cells=len(cfg['new_environment_ids']))))
    elif args.mode=='preflight':
        preflight(ROOT,args.output,args.workers)
    else:
        evaluate(ROOT,args.output,args.workers)
