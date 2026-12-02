"""Publish the verified T=200000 NIG depth results into the local atlas."""
from html.parser import HTMLParser
import json
from pathlib import Path
import shutil
import sys
import time
from urllib.parse import unquote, urlparse

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"src"),str(ROOT/"scripts"),str(ROOT/"empirical_study")]
import pandas as pd
from mpb.investigation.nig_depth_long import OUT,verify
from mpb.investigation.nig_article_study import atomic_json,digest
import build_atlas as atlas


class Links(HTMLParser):
    def __init__(self):
        super().__init__();self.urls=[];self.images=0;self.ids=set()
    def handle_starttag(self,tag,attrs):
        data=dict(attrs)
        self.ids.update([data['id']] if 'id' in data else [])
        self.urls.extend(data[k] for k in ['href','src'] if k in data)
        self.images+=tag=='img'


def main(out=OUT):
    out=Path(out).resolve();cfg=verify(out);A=out/"analysis"
    completion=json.loads((A/"completion.json").read_text())
    assert completion["status"]=="complete" and completion["T"]==200000 and completion["replications"]==1024
    assert completion["historical_policy_prefixes"]==525312 and completion["original_20k_endpoint_samples_exactly_equal"]
    for rel,sha in completion["artifact_sha256"].items():
        assert digest(A/rel)==sha,rel
    summary=pd.read_csv(A/"summary.csv")
    assert len(summary)==108*5*4 and set(summary.n)=={1024} and set(summary['T'])=={20000,50000,100000,200000}
    assert set(summary.policy)=={'MPB_N2','MPB_N3','MPB_N5','MPB_N10','TS'}
    catalog=ROOT/"empirical_study/studies.json";studies=json.loads(catalog.read_text());study=studies['NIG_plan_h']
    backup=out/"atlas_before_extension"
    if not backup.exists():
        backup.mkdir()
        for source in [catalog,atlas.ATLAS/"NIG_plan_h.html",atlas.ATLAS/"index.html",atlas.ATLAS/"build_manifest.json",ROOT/"empirical_study/NIG/NIG_plan_h/README.md"]:
            shutil.copy2(source,backup/source.name)
        shutil.copytree(atlas.ATLAS/"assets/NIG_plan_h",backup/"assets")
    study['runs']['long_horizon']=str(out.relative_to(ROOT))
    study['description']="Planning horizons 2, 3, 5 and 10 and Thompson Sampling run to 200,000 decisions in all 108 existing environments, with 1,024 paired replications per environment. The historical 20,000-decision prefixes are verified exactly."
    study['decision_horizon']=200000
    study['update']="19 November 2026 · T = 200,000 · 1,024 paired replications"
    study['notes']=("All four MPB horizons retain the N = 2 calibration: c = 1.125, scale floor 0.625, 50 real warm-up observations per arm, and the common NIG(0,1,3,2) prior. TS has no forced warm-up. "
        "The unchanged historical native solvers use fully relaxed planning, largest-first-allocation execution, empirical predicted rewards, and the real posterior-mean-leader scale fixed throughout each solve. "
        "Original81 and added27 cells retain their distinct historical seed schemes. Saved actions, states, counts and available planning/mechanism diagnostics are prefix-checked for every historical policy trajectory; TS is newly included in the 27 added cells. "
        "Results are reported at 20k, 50k, 100k and 200k. The expanded108 domain balances 36 environments per variance regime; the original81 domain is reported separately because its cell weights differ. These are conditional fixed-grid comparisons with transferred tuning, without policy reselection.")
    info=json.loads((A/"interpretation.json").read_text())
    study['findings']=info['interpretation'][4:12]
    study['scripts'] += [s for s in ['scripts/run_nig_depth_long.py','scripts/report_nig_depth_long.py','scripts/publish_nig_depth_long.py'] if s not in study['scripts']]
    historical={(label if label.startswith("Historical 20k:") else "Historical 20k: "+label):entry for label,entry in study['reports'].items() if entry[0]!='long_horizon'}
    study['reports']={"Long-horizon evaluation report":["long_horizon","analysis/report.html"],"Executed long-horizon notebook":["long_horizon","analysis/report.ipynb"],**historical}
    for key in ['figures','diagnostics']:
        for entry in study[key]:
            entry[1]='long_horizon';entry[2]='analysis/figures/'+entry[0]
    study['figures'][0][3]="At T = 200,000, environment-level mean paired regret differences from N = 2. Each point is one environment; 36 environments per variance regime, with 1,024 paired replications per cell. The vertical scale is asinh."
    study['figures'][1][3]="Planning-depth profiles at T = 200,000 on the original 81-cell grid, versus TS and N = 2; shaded pointwise 95% stratified paired bootstrap intervals."
    for entry in study['diagnostics']:
        entry[3]=entry[3].replace('when the inferior arm is noisier','across all three variance regimes')
        if not entry[3].endswith(' · T = 200,000'):
            entry[3]+=' · T = 200,000'
    if not any(entry[0]=='belief_diagnostics.png' for entry in study['diagnostics']):
        study['diagnostics'].append(['belief_diagnostics.png','long_horizon','analysis/figures/belief_diagnostics.png','Posterior mean error, uncertainty, adaptive gamma and exploration bonuses at T = 200,000, separately by variance regime.'])
    for section in study.get('figure_sections',[]):
        if section['id']=='duration':
            continue
        section['title']='Equal-variance long-horizon results'
        section['description']='All 36 equal-variance environments (nine historical anchors and 27 additional gaps) now include N = 2, 3, 5, 10 and TS at T = 200,000. Settings and historical MPB prefixes are unchanged.'
        for entry in section['figures']:
            entry[1]='long_horizon';entry[2]='analysis/figures/'+entry[0]
        section['figures'][0][3]='Final regret and paired depth effects across all 36 equal-variance gaps at T = 200,000. Connected points are descriptive cell means.'
        section['figures'][1][3]='Tail risk and recorded native cost at T = 200,000, averaged equally over the 36 equal-variance environments. Quantiles are within-cell summaries; timings describe the recorded workload.'
    study['figure_sections']=[section for section in study.get('figure_sections',[]) if section['id']!='duration']
    study['figure_sections'].insert(0,dict(id='duration',title='What changes after 20,000 decisions',
        description='Cumulative depth effects and differences in additional regret after the verified 20k prefixes, at 20k, 50k, 100k and 200k. Policies, cells and paired random streams are fixed; intervals are pointwise stratified paired bootstrap intervals.',
        figures=[['duration_effects.png','long_horizon','analysis/figures/duration_effects.png','Depth effects over decision horizon and regret accrued after 20k, separately for each variance regime.']],layout='figures-full'))
    data=[('region_comparisons.csv','analysis/region_comparisons.csv','Paired regional contrasts at every reporting time, including additional regret after 20k'),
          ('region_policy_summary.csv','analysis/region_policy_summary.csv','Policy outcomes, tails, learning and recorded cost by domain and reporting time'),
          ('first_switch_summary.csv','analysis/first_switch_summary.csv','First action divergence and pre/post20k action differences from N = 2'),
          ('recovery_summary.csv','analysis/recovery_summary.csv','Recovery after an incorrect posterior leader at 20k, with conditional denominators'),
          ('environment_depth_effects.csv','analysis/environment_depth_effects.csv','All 108 environment-level depth effects at T = 200,000'),
          ('policy_summary.csv','analysis/summary.csv','All environment-policy-horizon summaries'),
          ('cell_comparisons.csv','analysis/cell_comparisons.csv','Cell paired effects, intervals and Holm corrections'),
          ('long_horizon_setup.json','analysis/setup.json','Evaluation setup and prefix-verification scope'),
          ('protocol.json','protocol.json','Frozen long-horizon protocol, policies, seed domains and inference plan'),
          ('progress.json','evaluation/progress.json','Completion receipt for 110,592 paired cell-replication contexts'),
          ('completion.json','analysis/completion.json','Analysis, prefix and notebook verification receipt')]
    study['data']=[[name,'long_horizon',path,label] for name,path,label in data]
    for name in ['depth_environment_box_strip','nig_planning_depth_profiles','duration_effects','equal_variance_gap_profiles','equal_variance_cost_and_tail']:
        study['data'].append([name+'.pdf','long_horizon','analysis/figures/'+name+'.pdf',name.replace('_',' ')+' (PDF)'])
    atomic_json(catalog,studies)
    assets=atlas.ATLAS/'assets/NIG_plan_h';assets.mkdir(exist_ok=True)
    manifest=json.loads((atlas.ATLAS/'build_manifest.json').read_text())
    for name,run,path,_ in atlas.exports(study):
        source=ROOT/atlas.source(study,run,path)
        assert source.is_file(),source
        shutil.copy2(source,assets/name)
        manifest['exports']['assets/NIG_plan_h/'+name]=dict(source=str(source.relative_to(ROOT)),sha256=digest(source))
    atlas.organize('NIG_plan_h',study)
    (atlas.ATLAS/'NIG_plan_h.html').write_text(atlas.study_page('NIG_plan_h',study,assets))
    (atlas.ATLAS/'index.html').write_text(atlas.home_page(studies))
    for source in [catalog,Path(__file__),ROOT/'empirical_study/build_atlas.py']:
        manifest['inputs'][str(source.relative_to(ROOT))]=digest(source)
    atomic_json(atlas.ATLAS/'build_manifest.json',manifest)
    pages={}
    for name in ['NIG_plan_h.html','index.html']:
        page=atlas.ATLAS/name;links=Links();links.feed(page.read_text())
        for url in links.urls:
            parsed=urlparse(url)
            if parsed.scheme:continue
            if parsed.path:
                assert (page.parent/unquote(parsed.path)).exists(),(page,url)
            elif parsed.fragment:
                assert parsed.fragment in links.ids,(page,url)
        pages[name]=dict(images=links.images,links=len(links.urls),local_links_and_anchors_valid=True)
    for target,record in manifest['exports'].items():
        assert digest(atlas.ATLAS/target)==record['sha256'],target
    atomic_json(atlas.ATLAS/'nig_depth_long_validation.json',dict(status='passed',T=200000,paired_replications_per_environment=1024,
        environments=108,historical_policy_prefixes_verified=525312,pages=pages,all_export_hashes_valid=True,
        samples_sha256=digest(A/'regret_samples.npz')))
    state=json.loads((out/'campaign.json').read_text());state.update(status='complete',phase='complete',completed_at=time.time(),atlas=str(atlas.ATLAS/'NIG_plan_h.html'))
    atomic_json(out/'campaign.json',state)
    snapshots=out/'continuation_source_snapshot'
    for rel in ['src/mpb/investigation/nig_depth_long.py','scripts/run_nig_depth_long.py','scripts/report_nig_depth_long.py','scripts/publish_nig_depth_long.py','tests/investigation/test_nig_depth_long.py']:
        dest=snapshots/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/rel,dest)
    index=ROOT/'empirical_study/README.md'
    note=('The 19 November NIG planning-depth continuation runs all 108 environments to T = 200,000 with 1,024 paired replications for N = 2, 3, 5, 10 and TS. All saved 20k prefixes are verified; the atlas uses the regenerated long-horizon figures and findings.\n\n')
    if 'The 19 November NIG planning-depth continuation' not in index.read_text():
        index.write_text(index.read_text().replace('## Refresh the atlas\n',note+'## Refresh the atlas\n'))
    print(json.dumps(dict(status='complete',atlas=str(atlas.ATLAS/'NIG_plan_h.html'))),flush=True)


if __name__=='__main__':
    main()
