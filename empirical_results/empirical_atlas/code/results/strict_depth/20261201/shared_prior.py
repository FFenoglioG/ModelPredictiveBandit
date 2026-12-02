"""Supplementary search varying reward laws alone, keeping paper calibration and priors."""
from concurrent.futures import ProcessPoolExecutor
import json
import sys
import numpy as np
from run import OUT, STAGES, extract, run_cell,student
STAGES.update(shared_screen=(3,256),shared_confirm=(4,4096))

def design_shared():
    env=[]
    def add(family,mean,var):
        bb=family=='BB'
        env.append(dict(id=500+len(env),family=family,label='shared_prior',means=mean,variances=var,
            prior=[.5,.5] if bb else [0.,0.],mass=2 if bb else 1,G=10 if bb else 50,
            c=.375 if bb else 1.125,floor=.625))
    for best in [.8,.96,.985,.999]:
        for gap in [.002,.02,.1,.3]:
            p=[best,best-gap];add('BB',p,[x*(1-x) for x in p])
    for center in [-10.,-2.,2.,5.,10.,25.,50.]:
        for gap in [.05,.3]:
            for var in [[1.,1.],[.01,.01],[.01,.09],[.09,.01],[1.,3.]]:
                add('NIG',[center+gap/2,center-gap/2],var)
    return env

if __name__=='__main__':
    stage=sys.argv[1]
    cases=design_shared()
    protocol=dict(cases=cases,screen=dict(phase=3,reps=256),confirm=dict(phase=4,reps=4096),
        rule='Within each model require at least four runs with a strictly ordered first divergence. Independently retest up to two cells with positive pilot benefit ranked by the one-sided 80% lower paired t bound. If no eligible mean is positive, retest the single most frequently strictly divergent eligible cell, ties by ID. Count all these additions in the adjusted intervals.')
    path=OUT/'shared_protocol.json'
    if path.exists():assert json.loads(path.read_text())==protocol
    else:path.write_text(json.dumps(protocol,indent=2))
    if stage=='shared_confirm':
        chosen=[]
        for f in ['BB','NIG']:
            ranks=[]
            for e in cases:
                if e['family']!=f:continue
                ct,w=extract(e,'shared_screen')
                freq=(w[:,2]==1).sum()
                if freq<4:continue
                d=(ct[:,0,-1]-ct[:,1,-1])*(e['means'][0]-e['means'][1])
                ranks.append((d.mean(),d.mean()-student.ppf(.8,len(d)-1)*d.std(ddof=1)/np.sqrt(len(d)),freq,e['id']))
            positives=sorted([row for row in ranks if row[0]>0],key=lambda row:(-row[1],row[-1]))
            if positives:chosen.extend(r[-1] for r in positives[:2])
            elif ranks:chosen.append(max(ranks,key=lambda row:(row[2],-row[3]))[-1])
        (OUT/'shared_selection.json').write_text(json.dumps(chosen))
        cases=[e for e in cases if e['id'] in chosen]
    (OUT/stage).mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=6) as pool:list(pool.map(run_cell,[(e,stage) for e in cases]))
    print(stage,len(cases),flush=True)
