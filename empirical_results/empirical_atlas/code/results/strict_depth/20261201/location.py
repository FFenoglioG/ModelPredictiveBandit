"""Fresh targeted control. Both locations share centered Gaussian noise, labels and tie streams."""
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
from scipy.stats import t as student
from run import MASTER,OUT,T,backend

RULE=dict(phase=5,R=4096,centers=[0,10],gap=.05,variances=[.09,.01],prior=[0.,0.],kappa=1,alpha=3,beta=2,G=50,c=1.125,floor=.625,
    study='Fresh paired 2x2 location-by-depth experiment. Single endpoint: mean of (N1-N2 at center 10) minus (N1-N2 at center 0); two-sided paired 95% t interval. No outcome-based stopping.')
def block(first):
    counts=np.zeros((128,2,2,8),np.int32)
    w=np.full((128,2,14),np.nan)
    for i in range(128):
        rep=first+i
        s=[MASTER,5,559,rep]
        bank0=np.random.default_rng(s+[0]).normal([.025,-.025],[.3,.1],size=(T,2))
        first_label=int(np.random.default_rng(s+[1]).integers(2))
        tie=int(np.random.SeedSequence(s+[2]).generate_state(1,np.uint64)[0])
        for loc,bank in enumerate([bank0,bank0+10.]):
            for depth in [1,2]:
                backend().episode(0,T,50,1.125,.625,np.zeros(2),1.,bank,first_label,tie,depth,counts[i,loc,depth-1],w[i,loc])
    return counts,w

if __name__=='__main__':
    (OUT/'location_protocol.json').write_text(json.dumps(RULE,indent=2))
    with ProcessPoolExecutor(max_workers=6) as pool:
        chunks=list(pool.map(block,range(0,RULE['R'],128)))
    counts,w=(np.concatenate(x) for x in zip(*chunks))
    np.savez_compressed(OUT/'location.npz',counts=counts,witness=w)
    effect=.05*(counts[:,:,0,-1]-counts[:,:,1,-1])
    interaction=effect[:,1]-effect[:,0]
    half=student.ppf(.975,len(interaction)-1)*interaction.std(ddof=1)/np.sqrt(len(interaction))
    stats=dict(benefit_by_center=effect.mean(axis=0).tolist(),strict_runs_by_center=(w[:,:,2]==1).sum(axis=0).tolist(),
        mean_regret_by_center_depth=(.05*counts[:,:,:,-1].mean(axis=0)).tolist(),
        interaction=interaction.mean(),ci=[interaction.mean()-half,interaction.mean()+half])
    (OUT/'location_result.json').write_text(json.dumps(stats,indent=2))
    print(stats)
