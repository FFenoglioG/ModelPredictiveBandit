"""Exact rounded-value DP for the guarded two-arm relaxed NIG planner."""
import ctypes
from pathlib import Path
import subprocess

import numpy as np

from mpb.nig.convex_depth_native import backend, make_fallback

SOURCE = Path(__file__).with_name("native") / "convex_depth_dp_study.cpp"


def compile_backend(destination):
    destination=Path(destination).resolve();destination.parent.mkdir(parents=True,exist_ok=True)
    command=['/usr/bin/clang++','-std=c++17','-O3','-ffp-contract=off','-dynamiclib',str(SOURCE),'-o',str(destination)]
    subprocess.run(command,check=True,capture_output=True,text=True)
    return command


def solve_plan(path,N,mean,kappa,empirical,coefficient):
    mu,kap,r=[np.ascontiguousarray(v,dtype=float) for v in (mean,kappa,empirical)]
    if (N not in range(2,11) or any(v.shape!=(2,) or not np.isfinite(v).all() for v in (mu,kap,r))
        or np.any(kap<=0) or not np.isfinite(coefficient) or coefficient<0):
        raise ValueError('N in 2 through 10, two finite arms, positive kappa and C>=0 required')
    q=np.zeros((N,2));value=ctypes.c_double();used=ctypes.c_int();errors=[]
    callback=make_fallback(errors)
    code=backend(str(path)).nig_depth_plan(N,mu,kap,r,coefficient,callback,q,ctypes.byref(value),ctypes.byref(used))
    if code:raise RuntimeError(f'Depth plan failed ({code}): {errors}')
    return dict(allocations=q,objective=value.value,used_fallback=bool(used.value))


def episode(path,prior,bank,permutation,checkpoints,c,sigma_floor,G,seed,*,N):
    prior=np.ascontiguousarray(prior,dtype=float);bank=np.ascontiguousarray(bank,dtype=float)
    perm,cp=[np.ascontiguousarray(v,dtype=np.int32) for v in (permutation,checkpoints)]
    if (N not in range(2,11) or bank.ndim!=2 or bank.shape[1]!=2 or prior.shape!=(4,2)
        or not np.isfinite(prior).all() or not np.isfinite(bank).all() or np.any(prior[1]<=0)
        or np.any(prior[2]<=1) or np.any(prior[3]<=0) or not np.array_equal(np.sort(perm),[0,1])
        or not np.isfinite(c) or c<0 or not np.isfinite(sigma_floor) or sigma_floor<=0
        or isinstance(G,bool) or int(G)!=G or G<1 or len(bank)<2*G or cp.ndim!=1
        or len(cp)<2 or cp[0]!=0 or cp[-1]!=len(bank) or np.any(np.diff(cp)<=0)):
        raise ValueError('Invalid two-arm N=2 through 10 episode inputs')
    T=len(bank);L=len(cp)
    actions=np.zeros(T,np.uint8);counts=np.zeros((L,2),np.int32);states=np.zeros((L,4,2))
    q=np.full((L,N,2),np.nan);info=np.full((L,4),np.nan);timing=np.zeros(2);diag=np.zeros(4,np.int64)
    mechanism=np.zeros((L,3),np.int64)
    errors=[];callback=make_fallback(errors)
    code=backend(str(path)).nig_depth_episode(N,T,G,c,sigma_floor,prior,perm,bank,int(seed),L,cp,
        callback,actions,counts,states,q,info,timing,diag,mechanism)
    if code:raise RuntimeError(f'Depth episode failed ({code}): {errors}')
    return dict(actions=actions,observations=cp,counts=counts,states=states,q=q,objective=info[:,0],
        coefficient=info[:,1],Z=info[:,2],fallback_at_checkpoint=info[:,3],
        decision_seconds=timing[0],simulation_seconds=timing[1],decision_calls=diag[0],
        fractional_first_allocations=diag[1],exact_first_allocation_ties=diag[2],solver_fallbacks=diag[3],
        mechanism_counts=mechanism)
