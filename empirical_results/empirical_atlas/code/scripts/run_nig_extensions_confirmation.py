import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:os.environ[key]='1'
from pathlib import Path
import argparse,json,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from mpb.investigation.nig_extensions_confirmation import BASE,STUDIES,freeze,verify,preflight,batch
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['freeze','preflight','run','analyze']);p.add_argument('study',choices=STUDIES+['all']);p.add_argument('--workers',type=int,default=4);args=p.parse_args()
    for study in STUDIES if args.study=='all' else [args.study]:
        out=BASE/study;cfg=freeze(study) if args.mode=='freeze' else verify(out)
        if args.mode=='preflight':preflight(cfg,out,args.workers)
        if args.mode=='run':
            assert json.loads((out/'preflight.json').read_text())['status']=='passed'
            batch(cfg,out,'evaluation',cfg['replications'],cfg['T'],args.workers)
        if args.mode=='analyze':
            from mpb.investigation.nig_extensions_report import analyze
            analyze(out)
