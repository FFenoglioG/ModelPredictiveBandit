"""Exact three-policy BB episodes with distinct fixed MPB warm-ups."""
import ctypes
from functools import lru_cache
from pathlib import Path
import subprocess
import numpy as np


def compile_backend(destination):
    source=Path(__file__).with_name('native')/'uniform_comparison.cpp'
    command=['/usr/bin/clang++','-std=c++17','-O3','-ffp-contract=off','-dynamiclib',str(source),'-o',str(destination)]
    subprocess.run(command,check=True,capture_output=True,text=True)
    return command


@lru_cache(maxsize=4)
def backend(path):
    lib=ctypes.CDLL(str(Path(path).resolve()))
    def arr(t):return np.ctypeslib.ndpointer(t,flags='C_CONTIGUOUS')
    f64,i32,i64,u8,u64=map(arr,[np.float64,np.int32,np.int64,np.uint8,np.uint64])
    lib.bb_uniform_episode.argtypes=[ctypes.c_int,ctypes.c_int,i32,f64,f64,f64,i32,u8,u64,
        ctypes.c_int,i32,u8,u8,i32,f64,f64,f64,i64]
    lib.bb_uniform_episode.restype=ctypes.c_int
    return lib


def episode(path,alpha,beta,bank,permutation,checkpoints,cvs,Gs,seeds):
    a,b,cv=[np.ascontiguousarray(x,dtype=float) for x in [alpha,beta,cvs]]
    bank=np.ascontiguousarray(bank,dtype=np.uint8)
    perm,cp,g=[np.ascontiguousarray(x,dtype=np.int32) for x in [permutation,checkpoints,Gs]]
    seeds=np.ascontiguousarray(seeds,dtype=np.uint64)
    T,m=bank.shape;L=len(cp)
    if (m!=2 or a.shape!=(m,) or b.shape!=(m,) or cv.shape!=(2,) or g.shape!=(2,)
        or seeds.shape!=(3,) or np.any(a<=0) or np.any(b<=0) or np.any(cv<=0)
        or not np.isfinite(np.r_[a,b,cv]).all() or np.any(g<1) or T<m*max(g)
        or cp[0]!=0 or cp[-1]!=T or np.any(np.diff(cp)<=0)
        or not np.array_equal(np.sort(perm),np.arange(m)) or np.any(bank>1)):
        raise ValueError('Invalid three-policy BB inputs')
    actions=np.zeros((3,T),np.uint8);rewards=np.zeros_like(actions)
    snapshots=np.zeros((3,L,2,m),np.int32)
    q=np.full((2,L,2,m),np.nan);info=np.full((2,L,3),np.nan)
    timing=np.zeros((3,2));diag=np.zeros((3,3),np.int64)
    status=backend(str(path)).bb_uniform_episode(m,T,g,cv,a,b,perm,bank,seeds,L,cp,
        actions,rewards,snapshots,q,info,timing,diag)
    if status:raise RuntimeError(f'Native BB episode status {status}')
    counts=snapshots[:,:,0];successes=snapshots[:,:,1]
    return dict(bank=bank,permutation=perm,observations=cp,actions=actions,rewards=rewards,
        counts=counts,successes=successes,state_alpha=a+successes,state_beta=b+counts-successes,
        q=q,objective=info[:,:,0],coefficient=info[:,:,1],stationarity_residual=info[:,:,2],
        decision_seconds=timing[:,0],simulation_seconds=timing[:,1],decision_calls=diag[:,0],
        fractional_first_allocations=diag[:2,1],exact_first_allocation_ties=diag[:2,2])


def pair_view(a,p):
    """A view for the existing independent MPB/TS replay validator."""
    result={k:a[k] for k in ['bank','permutation','observations']}
    for k in ['actions','rewards','counts','successes','state_alpha','state_beta',
              'decision_seconds','simulation_seconds','decision_calls']:
        result[k]=a[k][[p,2]]
    for k in ['q','objective','coefficient','stationarity_residual','fractional_first_allocations','exact_first_allocation_ties']:
        result[k]=a[k][p]
    return result
