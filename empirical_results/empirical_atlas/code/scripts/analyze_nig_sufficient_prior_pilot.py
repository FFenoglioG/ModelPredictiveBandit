import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:os.environ[key]='1'
from pathlib import Path
import argparse,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from mpb.investigation import nig_sufficient_prior_report as report
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['analyze','figures','report']);args=parser.parse_args()
    getattr(report,args.mode)()
