"""Benchmark and extend all four fixed NIG 10/20-arm atlas evaluations."""
import os
for name in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:
    os.environ[name]='1'
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/nig-multiarm-extension-mpl')
os.environ.setdefault('MPLBACKEND','Agg')
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from mpb.investigation.nig_multiarm_extension import run

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--benchmark-only',action='store_true')
    args=parser.parse_args()
    assert 1<=args.workers<=4
    run(args.workers,args.benchmark_only)
