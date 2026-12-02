"""Analyze the selected-gap follow-ups and publish their figures to the atlas."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from html import escape
import multiprocessing
from pathlib import Path
import shutil

import nbformat as nb
import numpy as np
import pandas as pd

from publish_two_arm_sweeps import LocalLinks, atlas
from report_two_arm_sweeps import (
    COLORS, METRICS, POLICIES, analyze_environment, anchor_name, case_label, diagnostic_figures,
    distribution_figure, example_table, holm, plt, profiles, ratio_label, save, setting,
)
from run_two_arm_followups import AXES, GAPS, followup_path
from run_two_arm_sweeps import ROOT, atomic_json, digest, fingerprint, read

AXIS_LABEL = {'BB': 'Mean midpoint (θ₁ + θ₂)/2', 'NIG': 'Variance ratio ρ = σ₂²/σ₁²'}
SWEEP = {'BB': 'position', 'NIG': 'variance-ratio'}


def profile_figure(cfg, frame, prior, dest):
    family, gap = cfg['family'], cfg['fixed_gap']
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout='constrained')
    for i, (metric, ax) in enumerate(zip(METRICS, axes)):
        for table, color, style, label in [
                (prior, '#777d82', '--', 'Earlier sweep, Δ = 0.05'),
                (frame, COLORS[0], '-', f'Follow-up, Δ = {gap:g}')]:
            x = table.value
            ax.plot(x, table[metric], style+'o', color=color, lw=1.65, ms=4, label=label)
            ax.fill_between(x, table[metric+'_low'], table[metric+'_high'], color=color, alpha=.12, lw=0)
        ax.axhline(0, color='#aaaaaa', lw=.8)
        ax.set(title=['Mean performance', 'Median performance'][i],
               xlabel=AXIS_LABEL[family],
               ylabel=['Mean MPB − TS regret', 'MPB − TS median regret'][i])
        if family == 'NIG':
            ax.set_xscale('log')
            ax.set_xticks(frame.value, [ratio_label(x) for x in frame.value], rotation=90, fontsize=8.5)
            ax.minorticks_off()
        else:
            # The endpoints added at Δ=0.2 sit just inside the two outer shared positions.
            ax.set_xticks(prior.value, [f'{x:g}' for x in prior.value], fontsize=8.5)
        ax.legend(fontsize=8)
    foot = 'Negative values favor MPB. Shading shows pointwise 95% paired bootstrap intervals.'
    if family == 'BB':
        foot += '\nThe two new endpoints are at midpoints 0.125 and 0.875.'
    fig.supxlabel(foot, fontsize=9)
    fig.suptitle(f'{family} {SWEEP[family]} follow-up at Δ = {gap:g}\n'
                 f'{setting(cfg)} · {cfg["replications"]:,} paired replications per environment')
    save(fig, dest/'mean_median_followup', vector=True)


def value_label(family, x):
    return f'{x:g}' if family == 'BB' else ratio_label(x)


def summarize(cfg, frame, paired, anchors, summary):
    family, gap = cfg['family'], cfg['fixed_gap']
    key = 'midpoint' if family == 'BB' else 'ρ'
    fav = frame[frame.mean_difference < 0]
    high, low = (frame.loc[frame.mean_difference.idxmax()], frame.loc[frame.mean_difference.idxmin()])
    significant = paired[paired.p_holm < .05]
    sig_mpb = (significant.mean_difference < 0).sum()
    sig_ts = (significant.mean_difference > 0).sum()
    paragraphs = [
        f'At Δ = {gap:g}, MPB had lower mean regret at {len(fav)} of 11 levels and lower median regret '
        f'at {(frame.median_difference < 0).sum()}. After Holm adjustment across the 11 paired mean '
        f'comparisons, {sig_mpb} favored MPB and {sig_ts} favored Thompson Sampling.',
        f'The mean MPB minus TS difference ranged from {low.mean_difference:+.2f} at {key} '
        f'{value_label(family, low.value)} to {high.mean_difference:+.2f} at {key} {value_label(family, high.value)}.',
    ]
    if family == 'BB':
        reference = frame[np.isclose(frame.value, .5)].iloc[0].mean_difference
        reference_label = 'At the original centered BB condition'
    else:
        reference = frame[frame.value.isin([1/3, 1., 3.])].mean_difference.mean()
        reference_label = 'Averaging the three original NIG gap-sweep ratios (1/3, 1 and 3)'
    parents = float(cfg['parent_selected_gap_effect']['mean_difference'])
    paragraphs.append(f'{reference_label}, the fresh mean difference was {reference:+.2f}, compared with '
                      f'{parents:+.2f} in the earlier gap sweep.')
    warm = 2*cfg['policy_specs'][0]['G']
    for env, _, curves, examples, _ in anchors:
        baseline = summary[summary.environment == env['id']].set_index('policy').loc[POLICIES]
        mpb, ts = baseline.iloc[0], baseline.iloc[1]
        early = curves[(curves.policy == 'MPB') & (curves.t == warm)].iloc[0].paired_difference
        paragraphs.append(f'At {case_label(cfg, env)}, mean regret was {mpb.mean_regret:.2f} for MPB and '
                          f'{ts.mean_regret:.2f} for TS. At decision {warm} the mean difference was {early:+.2f}. '
                          f'The upper 10% of outcomes averaged {mpb.ES90:.2f} and {ts.ES90:.2f}, respectively. '
                          f'The largest paired difference was {examples[1]["difference"]:+.2f}, from '
                          f'{examples[1]["counts"][0,-1,1]:,} inferior pulls by MPB and '
                          f'{examples[1]["counts"][1,-1,1]:,} by TS.')
    return paragraphs


def render_reports(cfg, dest, anchors, findings):
    family, gap = cfg['family'], cfg['fixed_gap']
    title = f'{family} {SWEEP[family]} sweep at gap {gap:g}'
    prior = 'Beta(1, 1)' if family == 'BB' else 'NIG(0, 1, 3, 2)'
    means = 'θ₁ = midpoint + Δ/2 and θ₂ = midpoint − Δ/2.' if family == 'BB' else 'θ = (+Δ/2, −Δ/2) and variances (1, ρ).'
    overview = [
        f'{means} {cfg["level_construction"]}',
        f'Both policies use the same independent {prior} priors. MPB uses the frozen two-stage relaxed '
        'planner with a largest-first-allocation action rule. Its forced warm-up counts toward regret. '
        'Thompson Sampling has no forced warm-up.',
        f'The earlier gap sweep identified Δ = {gap:g} as the largest mean-regret advantage for MPB. '
        f'Each new environment uses {cfg["replications"]:,} independent paired replications '
        'with common per-arm reward stacks and randomized arm labels. The curves at Δ = 0.05 show the earlier independent samples.',
        'Mean and median effects subtract the corresponding TS statistic. Bands show pointwise 95% paired '
        'bootstrap intervals. The paired effects table also includes the median of paired differences, '
        'paired win probabilities, and Holm-adjusted mean tests.',
    ]
    sections = [('Sensitivity to '+SWEEP[family], ['mean_median_followup.png'], 'axis_profiles.csv'),
                ('Outcome distributions and paired effects', [], 'paired_effects.csv'),
                ('Learning, decisions and posterior diagnostics', [], None),
                ('Representative extreme outcomes', [], 'extreme_examples.csv'),
                ('Final regret, recovery and computational cost', [], 'policy_summary.csv')]
    for env, *_ in anchors:
        key = anchor_name(cfg, env)
        for i, prefix in enumerate(['distribution', 'diagnostics', 'extremes'], start=1):
            sections[i][1].append(f'{prefix}_{key}.png')

    md, code = nb.v4.new_markdown_cell, nb.v4.new_code_cell
    rel = dest.relative_to(ROOT)
    cells = [md(f'# {title}\n\n{setting(cfg)}\n\n'+'\n\n'.join(overview)), code(f'''from pathlib import Path
import json
from IPython.display import Image, display
import pandas as pd

working = Path.cwd()
relative_analysis = Path({str(rel)!r})
analysis = working if (working / "comparison_profiles.csv").is_file() else next(
    p / relative_analysis for p in (working, *working.parents) if (p / relative_analysis).is_dir())
protocol = json.loads((analysis.parent / "protocol.json").read_text())
envs = pd.DataFrame(protocol["environments"])
display(envs[["id", "theta", "variances", "gap", "midpoint", "rho"]])
display(protocol["formulation"])

def show(*images):
    for image in images:
        display(Image(filename=str(analysis / image)))
''')]
    parts = [f'<h1>{title}</h1><p>{escape(setting(cfg))}</p>',
             *(f'<p>{escape(s)}</p>' for s in overview)]
    for heading, figures, data in sections:
        cells.append(md('## '+heading))
        commands = []
        if figures:
            commands.append(f'show(*{figures!r})')
        if data:
            commands.append(f'display(pd.read_csv(analysis / {data!r}).round(4))')
        cells.append(code('\n'.join(commands)))
        parts.append(f'<h2>{escape(heading)}</h2>')
        for image in figures:
            parts.append(f'<img src="{image}" alt="{escape(heading)}">')
            vector = (dest/image).with_suffix('.svg')
            if vector.exists():
                parts.append(f'<p><a href="{vector.name}">Vector figure</a></p>')
        if data:
            parts.append(f'<p><a href="{data}">Download data</a></p>')
    cells.append(md('## Interpretation\n\n'+'\n\n'.join(findings)))
    notebook = nb.v4.new_notebook(cells=cells, metadata={'kernelspec': {
        'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}})
    nb.write(notebook, dest/'report.ipynb')
    parts += ['<h2>Interpretation</h2>', *(f'<p>{escape(s)}</p>' for s in findings),
              '<h2>Reproducibility</h2><p><a href="report.ipynb">Analysis notebook</a> · '
              '<a href="../protocol.json">Frozen protocol</a> · <a href="comparison_profiles.csv">Both gap profiles</a> · '
              '<a href="regret_samples.npz">Paired samples</a> · <a href="curves.csv.gz">All trajectory summaries</a></p>']
    header = ('<!doctype html><html lang="en"><meta charset="utf-8">'
              f'<title>{title}</title><style>body{{font:16px/1.55 system-ui;max-width:1100px;'
              'margin:36px auto;padding:0 20px;color:#172331}'
              'img{max-width:100%;display:block}h2{margin-top:2em}</style>')
    body = header + '\n'.join(parts) + '</html>\n'
    LocalLinks(dest).feed(body)
    (dest/'report.html').write_text(body)


def analyze(family, workers):
    out = followup_path(family)
    cfg = read(out/'protocol.json')
    progress = read(out/'evaluation/progress.json')
    assert progress['status'] == 'complete' and progress['completed'] == 11*cfg['replications']
    assert read(out/'selection.json')['protocol_sha256'] == fingerprint(cfg)
    prior_path = ROOT/cfg['parent']/'analysis/axis_profiles.csv'
    assert digest(prior_path) == cfg['parent_profile_sha256']
    previous = pd.read_csv(prior_path)
    prior = previous[previous.axis == AXES[family]].copy()
    dest = out/'analysis'
    dest.mkdir(exist_ok=True)
    envs = {e['id']: e for e in cfg['environments']}
    pairs, boot, statistics, trajectories, anchors, samples, examples = [], {}, [], [], [], [], []
    jobs = ((cfg, out, e) for e in envs.values())
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        for eid, checkpoints, endpoint, pair, draws, summary, curves, ex in pool.map(analyze_environment, jobs):
            env = envs[eid]
            pairs.append(dict(environment=eid, gap=env['gap'], midpoint=env['midpoint'], rho=env['rho'], **pair))
            boot[eid] = draws
            statistics.extend(summary)
            trajectories.append(curves)
            samples.append(endpoint)
            if ex:
                anchors.append((env, checkpoints, curves, ex, endpoint))
                examples.extend(example_table(cfg, env, checkpoints, ex))
            print(f'{family} follow-up verified {len(samples)}/11 environments', flush=True)
    pair_table = pd.DataFrame(pairs).set_index('environment')
    pair_table['p_holm'] = holm(pair_table.p_value)
    summary = pd.DataFrame(statistics)
    frame = profiles(cfg, pair_table, boot)
    comparison = pd.concat([prior.assign(gap=.05), frame.assign(gap=cfg['fixed_gap'])], ignore_index=True)
    for name, data in [('axis_profiles.csv', frame), ('comparison_profiles.csv', comparison),
                       ('paired_effects.csv', pair_table.reset_index()), ('policy_summary.csv', summary),
                       ('curves.csv.gz', pd.concat(trajectories)), ('extreme_examples.csv', pd.DataFrame(examples))]:
        data.to_csv(dest/name, index=False)
    np.savez_compressed(dest/'regret_samples.npz', regret=np.stack(samples),
                        environment_ids=np.array(list(envs)), policies=np.array(POLICIES))
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                         'pdf.fonttype': 42, 'svg.fonttype': 'none'})
    profile_figure(cfg, frame, prior, dest)
    zoom = 25*np.ceil(max(np.quantile(x, .9, axis=0).max() for *_, x in anchors)/25)
    for env, cp, curves, ex, x in anchors:
        distribution_figure(cfg, env, x, dest, zoom)
        diagnostic_figures(cfg, env, cp, curves, ex, dest)
    findings = summarize(cfg, frame, pair_table, anchors, summary)
    render_reports(cfg, dest, anchors, findings)
    atomic_json(dest/'completion.json', dict(
        completed_replications=progress['completed'], environment_count=len(samples),
        verified_raw_hashes=True, verified_replication_ids=True, verified_action_endpoints=True,
        protocol_sha256=digest(out/'protocol.json'), selection_sha256=digest(out/'selection.json'),
        findings=findings, analysis_code_sha256=digest(__file__),
        outputs={p.name: digest(p) for p in dest.iterdir() if p.is_file() and p.name != 'completion.json'}))


def publish():
    catalog = ROOT/'empirical_study/studies.json'
    studies = read(catalog)
    manifest_path = atlas.ATLAS/'build_manifest.json'
    manifest = read(manifest_path)
    alias = 'selected_gap_followup'
    for family, gap in GAPS.items():
        out = followup_path(family)
        dest = out/'analysis'
        done = read(dest/'completion.json')
        assert done['completed_replications'] == 11*2048 and done['verified_raw_hashes']
        assert all(digest(dest/name) == sha for name, sha in done['outputs'].items())
        key = f'{family}_2_arm'
        study = studies[key]
        study['runs'][alias] = str(out.relative_to(ROOT))
        label = f'Selected-gap {SWEEP[family]} sweep at Δ = {gap:g}'
        study['reports'][label] = [alias, 'analysis/report.html']
        study['reports']['Selected-gap sweep notebook'] = [alias, 'analysis/report.ipynb']
        for script in ['scripts/run_two_arm_followups.py', 'scripts/report_two_arm_followups.py']:
            if script not in study['scripts']:
                study['scripts'].append(script)
        figures = [['followup_mean_median.png', alias, 'analysis/mean_median_followup.png', label]]
        for name in sorted(dest.glob('distribution_*.png')):
            suffix = name.stem.removeprefix('distribution_')
            case = {'center_0p5': 'midpoint 0.5', 'rho_1over9': 'ratio 1/9', 'rho_9': 'ratio 9'}[suffix]
            figures.append(['followup_'+name.name, alias, 'analysis/'+name.name, 'Final regret at '+case])
        sections = [s for s in study.get('figure_sections', []) if s['id'] != 'selected-gap']
        note = done['findings'][0] + ' See Source files for the full report and data.'
        study['figure_sections'] = [dict(id='selected-gap', title=label, figures=figures,
                                         layout='figures-featured', description=note), *sections]
        data = ['followup_axis_profiles.csv', alias, 'analysis/axis_profiles.csv', 'Selected-gap profile data and intervals']
        study['data'] = [x for x in study['data'] if x[0] != data[0]] + [data]
        assets = atlas.ATLAS/'assets'/key
        for name, run, rel, _ in [*figures, data]:
            src = ROOT / atlas.source(study, run, rel)
            shutil.copyfile(src, assets/name)
            manifest['exports'][f'assets/{key}/{name}'] = dict(source=str(src.relative_to(ROOT)), sha256=digest(src))
        atlas.organize(key, study)
        page = atlas.study_page(key, study, assets)
        LocalLinks(atlas.ATLAS).feed(page)
        (atlas.ATLAS/f'{key}.html').write_text(page)
    atomic_json(catalog, studies)
    for path in [catalog, Path(__file__).resolve()]:
        manifest['inputs'][str(path.relative_to(ROOT))] = digest(path)
    atomic_json(manifest_path, manifest)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('target', choices=[*GAPS, 'publish'])
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if args.target == 'publish':
        publish()
    else:
        analyze(args.target, args.workers)
