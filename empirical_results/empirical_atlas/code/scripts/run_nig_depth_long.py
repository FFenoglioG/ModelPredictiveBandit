"""Benchmark then run the fixed NIG planning horizons to T=200000."""
import os
for key in ["OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS"]:
    os.environ[key]="1"
os.environ.setdefault("MPLCONFIGDIR","/private/tmp/nig-depth-long-mpl")
os.environ.setdefault("MPLBACKEND","Agg")
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from mpb.investigation.nig_depth_long import OUT, run

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=OUT)
    p.add_argument("--workers",type=int,default=6)
    p.add_argument("--benchmark-only",action="store_true")
    a=p.parse_args()
    assert 1<=a.workers<=8
    run(a.output,a.workers,a.benchmark_only)
