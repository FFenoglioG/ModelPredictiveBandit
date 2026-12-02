import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:os.environ[key]='1'
from pathlib import Path
import argparse,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from mpb.investigation.nig_exploration_extensions import BASE,STUDIES
from mpb.investigation import nig_extensions_report as report
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['analyze','figures','report']);parser.add_argument('study',choices=STUDIES+['all']);args=parser.parse_args()
    for study in STUDIES if args.study=='all' else [args.study]:getattr(report,args.mode)(BASE/study)
