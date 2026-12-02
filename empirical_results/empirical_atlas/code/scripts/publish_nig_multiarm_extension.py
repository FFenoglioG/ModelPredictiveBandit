"""Publish the verified R1024 NIG 10/20-arm reports into the offline atlas."""
import json
from pathlib import Path
import shutil
import sys
import time
from urllib.parse import unquote,urlparse

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(ROOT/'empirical_study')]
from mpb.investigation.nig_multiarm_extension import OUT,SOURCES,folder,load
from mpb.investigation.nig_article_study import atomic_json,digest
from publish_nig_depth_long import Links
import build_atlas as atlas


def main(out=OUT):
    out=Path(out).resolve();A=out/'analysis';completion=load(A/'completion.json')
    assert completion['status']=='complete' and completion['replications']==1024
    assert completion['paired_contexts']==90112 and completion['historical_raw_preserved']
    for rel,sha in completion['artifact_sha256'].items():
        assert digest(A/rel)==sha,rel
    catalog=ROOT/'empirical_study/studies.json';studies=load(catalog);study=studies['NIG_10_20']
    backup=out/'atlas_before_extension'
    if not backup.exists():
        backup.mkdir()
        for p in [catalog,atlas.ATLAS/'NIG_10_20.html',atlas.ATLAS/'index.html',atlas.ATLAS/'build_manifest.json',ROOT/'empirical_study/NIG/NIG_10_20/README.md']:
            shutil.copy2(p,backup/p.name)
        shutil.copytree(atlas.ATLAS/'assets/NIG_10_20',backup/'assets')
    alias={'unrestricted':'unrestricted','restricted10':'noisier_runners_up_10','restricted20':'noisier_runners_up_20'}
    for key,name in alias.items():
        study['runs'][name+'_historical256']=str(SOURCES[key].relative_to(ROOT))
        study['runs'][name]=str((out/key).relative_to(ROOT))
    study['runs']['extension']=str(out.relative_to(ROOT))
    study['description']='All 88 existing 10- and 20-arm environments now have 1,024 paired replications at T = 200,000, combining the original 256 with 768 new pairs per environment. Unrestricted and noisier-runner-up populations retain their separate settings and comparisons.'
    study['update']='20 November 2026 · 1,024 paired replications per environment'
    study['decision_horizon']=200000
    study['notes']='The unrestricted selected MPB uses c = 1, G = 20 and scale floor 0.004; its frozen two-arm transfer reference retains c = 1.125, G = 50 and floor 0.625. The noisier-runner-up studies retain c = 1, G = 20 and floor 0.625. All use N = 2, the unchanged common NIG prior, and the historical fully relaxed planning and largest-first-allocation execution. The real posterior-mean-leader scale stays fixed during each solve. TS has no forced warm-up. No calibration, environment generation or policy selection was repeated. Original raw blocks are retained byte for byte and all new paired streams use replication IDs 256–1023 under the original seed law. Hierarchical intervals account for environment and paired-replication variation; more replications do not increase the number of environments.'
    study['findings']=load(A/'interpretation.json')['findings']
    for name in ['scripts/extend_nig_multiarm.py','scripts/report_nig_multiarm_extension.py','scripts/publish_nig_multiarm_extension.py','scripts/complete_nig_multiarm_extension.py','src/mpb/investigation/nig_multiarm_extension.py']:
        if name not in study['scripts']:study['scripts'].append(name)
    study['reports']={
        'Merged evaluation report':['extension','analysis/report.html'],
        'Executed overview notebook':['extension','analysis/report.ipynb'],
        'Unrestricted holdout report':['unrestricted','holdout/analysis/report.html'],
        'Unrestricted holdout notebook':['unrestricted','holdout/analysis/report.ipynb'],
        '10-arm noisier-runner-up report':['noisier_runners_up_10','analysis/report.html'],
        '10-arm noisier-runner-up notebook':['noisier_runners_up_10','analysis/report.ipynb'],
        '20-arm confirmation report':['noisier_runners_up_20','analysis/report.html'],
        '20-arm confirmation notebook':['noisier_runners_up_20','analysis/report.ipynb'],
        'Historical 256: unrestricted notebook':['unrestricted_historical256','holdout/analysis/report.ipynb'],
        'Historical 256: 10-arm report':['noisier_runners_up_10_historical256','analysis/report.html'],
        'Historical 256: 20-arm notebook':['noisier_runners_up_20_historical256','analysis/report.ipynb'],
    }
    study['figures']=[['regret_trajectories_noisier_runners_up_10_20.png','extension',
        'analysis/figures/regret_trajectories_noisier_runners_up_10_20.png',
        'Noisier-runner-up trajectories with 1,024 paired replications in each of the existing 10 ten-arm and 30 twenty-arm environments. Bands are pointwise 95% environment-level t intervals.']]
    study['diagnostics']=[
        ['unrestricted_paired_trajectories.png','unrestricted','holdout/analysis/paired_trajectories.png','Unrestricted holdout trajectories, including the frozen two-arm transfer reference; 24 environments per arm count and 1,024 paired replications per environment.'],
        ['unrestricted_final_regret_ecdf.png','unrestricted','holdout/analysis/final_regret_ecdf.png','Updated unrestricted final regret distributions. Equal environment weights within each arm count.'],
        ['noisier_runners_up_10_distributions.png','noisier_runners_up_10','analysis/figures/outcome_distributions.png','Updated outcome and paired-difference distributions in the ten-arm noisier-runner-up population.'],
        ['noisier_runners_up_20_distributions.png','noisier_runners_up_20','analysis/outcome_distributions.png','Updated outcome and paired-difference distributions in the twenty-arm noisier-runner-up population.'],
    ]
    study['figure_sections']=[dict(id='comparison',title='Paired effects, tails and learning',
        description='The four environment groups remain separate. Intervals resample environments and paired seeds; ES90 averages the worst 10% of outcomes within each environment. Cost uses only the additional replication cohort.',
        figures=[['ensemble_comparison.png','extension','analysis/figures/ensemble_comparison.png','Final mean paired effects with 95% hierarchical intervals and mean versus upper-tail risk.'],
                 ['learning_and_cost.png','extension','analysis/figures/learning_and_cost.png','Late failures, final posterior-leader identification and native episode cost. Late failure means at most 10% optimal-arm pulls in the last 2,000 decisions.']],layout='figures-full')]
    # Keep the established exports consumed by nig_multiarm() and provide the
    # complete combined tables, protocols and verification receipts alongside.
    study['data']=[
        ['unrestricted_policies.csv','unrestricted','holdout/analysis/policy_summary.csv','Unrestricted policy results'],
        ['unrestricted_comparisons.csv','unrestricted','holdout/analysis/paired_comparisons.csv','Unrestricted paired comparisons'],
        ['noisier_runners_up_10.json','noisier_runners_up_10','analysis/interpretation.json','10-arm restricted estimates'],
        ['noisier_runners_up_20.json','noisier_runners_up_20','analysis/completion.json','20-arm restricted estimates'],
    ]
    for name,label in [('policy_summary.csv','All final policy outcomes, tails and learning'),('paired_comparisons.csv','All paired effects and hierarchical, fixed-suite and environment-level intervals'),('environment_comparisons.csv','Environment-level paired comparisons and Holm corrections'),('computational_cost.csv','Native cost separated by historical and additional cohorts'),('merge_verification.csv','Replication counts and raw bytes for all 88 environments'),('merge_verification.json','Historical preservation and frozen-setting verification'),('setup.json','Evaluation and inference setup'),('completion.json','Analysis and notebook completion')]:
        study['data'].append([name,'extension','analysis/'+name,label])
    study['data'].append(['benchmark.json','extension','benchmark.json','Full-horizon benchmark, storage estimate and historical replay gate'])
    study['data'].append(['benchmark_audit.json','extension','benchmark_audit.json','Full policy coverage in the prelaunch replay and corrected timing scope'])
    study['data'].append(['execution_runtime.json','extension','execution_runtime.json','Runtime and library hashes for the additional replication cohort'])
    if (out/'interruption_recovery.json').exists():
        study['data'].append(['interruption_recovery.json','extension','interruption_recovery.json','Verified recovery after interruption, with separate execution-segment timings'])
    for key,name in alias.items():
        path='holdout/protocol.json' if key=='unrestricted' else 'protocol.json'
        study['data'].append([key+'_protocol.json',name,path,key+' frozen extension protocol'])
    for name in ['regret_trajectories_noisier_runners_up_10_20','ensemble_comparison','learning_and_cost']:
        study['data'].append([name+'.pdf','extension','analysis/figures/'+name+'.pdf',name.replace('_',' ')+' (PDF)'])
        study['data'].append([name+'.svg','extension','analysis/figures/'+name+'.svg',name.replace('_',' ')+' (SVG)'])
    study['readme_appendix']='The 20 November replication extension preserves all original raw arrays and adds 768 independent paired replications per environment. The runner benchmarks and checks historical replay before dispatch; reports and atlas assets are regenerated from the merged 1,024-pair samples. The initial timing and storage estimate omitted the unrestricted transfer-reference policy; the separate full-policy replay exercised that policy before evaluation. benchmark_audit.json retains this distinction and the corrected estimate from those prelaunch receipts. See the overview report and merge-verification receipt for scope and limitations.'
    atomic_json(catalog,studies)
    assets=atlas.ATLAS/'assets/NIG_10_20';assets.mkdir(exist_ok=True)
    manifest=load(atlas.ATLAS/'build_manifest.json')
    for name,run,path,_ in atlas.exports(study):
        source=ROOT/atlas.source(study,run,path);assert source.is_file(),source
        shutil.copy2(source,assets/name)
        manifest['exports']['assets/NIG_10_20/'+name]=dict(source=str(source.relative_to(ROOT)),sha256=digest(source))
    atlas.organize('NIG_10_20',study)
    (atlas.ATLAS/'NIG_10_20.html').write_text(atlas.study_page('NIG_10_20',study,assets))
    (atlas.ATLAS/'index.html').write_text(atlas.home_page(studies))
    for p in [catalog,Path(__file__),ROOT/'empirical_study/build_atlas.py']:
        manifest['inputs'][str(p.relative_to(ROOT))]=digest(p)
    atomic_json(atlas.ATLAS/'build_manifest.json',manifest)
    pages={}
    for name in ['NIG_10_20.html','index.html']:
        page=atlas.ATLAS/name;links=Links();links.feed(page.read_text())
        for url in links.urls:
            parsed=urlparse(url)
            if parsed.scheme:continue
            if parsed.path:assert (page.parent/unquote(parsed.path)).exists(),(page,url)
            elif parsed.fragment:assert parsed.fragment in links.ids,(page,url)
        pages[name]=dict(images=links.images,links=len(links.urls),all_local_links_and_anchors_valid=True)
    for target,row in manifest['exports'].items():
        assert digest(atlas.ATLAS/target)==row['sha256'],target
    atomic_json(atlas.ATLAS/'nig_multiarm_extension_validation.json',dict(status='passed',T=200000,
        replications_per_environment=1024,environments=88,paired_contexts=90112,
        original_256_preserved=True,all_export_hashes_valid=True,pages=pages))
    snapshot=out/'extension_source_snapshot'
    for rel in [*study['scripts'][-5:],'tests/investigation/test_nig_multiarm_extension.py','AGENTS.md']:
        dest=snapshot/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/rel,dest)
    atomic_json(out/'campaign.json',dict(status='complete',completed_at=time.time(),
        atlas=str(atlas.ATLAS/'NIG_10_20.html'),environments=88,replications=1024))
    print(json.dumps(dict(status='complete',atlas=str(atlas.ATLAS/'NIG_10_20.html'))),flush=True)


if __name__=='__main__':main()
