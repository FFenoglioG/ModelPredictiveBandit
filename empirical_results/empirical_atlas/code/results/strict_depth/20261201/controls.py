"""Prespecified supplementary confirmation of a paper environment if it exhibits a strict first divergence."""
import json
from concurrent.futures import ProcessPoolExecutor
from run import OUT,design,extract,run_cell

RULE='For each model, if any paper environment has a first divergence with two strictly ordered one-step scores, independently retest the paper environment with the highest number of such runs, ties by lowest ID. Include these additional tests in the common Bonferroni family.'
if __name__=='__main__':
    import sys
    p=OUT/'paper_control_rule.txt'
    if sys.argv[1]=='freeze':
        p.write_text(RULE+'\n')
    else:
        assert p.read_text().strip()==RULE
        cases=design()
        selected=[]
        for family in ['BB','NIG']:
            ranks=[]
            for e in cases:
                if e['family']==family and e['label']=='paper':
                    count,w=extract(e,'screen')
                    frequency=int((w[:,2]==1).sum())
                    if frequency:ranks.append((frequency,-e['id']))
            if ranks: selected.append(-max(ranks)[1])
        (OUT/'paper_selection.json').write_text(json.dumps(selected))
        (OUT/'confirm').mkdir(exist_ok=True)
        with ProcessPoolExecutor(max_workers=2) as pool:list(pool.map(run_cell,[(cases[i],'confirm') for i in selected]))
        print('Additional paper cells:',selected)
