"""Publish four-panel main figures using the saved gap and selected-gap sweeps."""
import argparse
from pathlib import Path
import shutil

from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np
import pandas as pd

from publish_two_arm_sweeps import LocalLinks, atlas
from report_two_arm_sweeps import (
    COLORS, METRICS, POLICIES, anchor_name, plt, ratio_label, save, setting,
)
from run_two_arm_followups import AXES, GAPS, followup_path
from run_two_arm_sweeps import ROOT, atomic_json, digest, read, study_path

MAIN = 'main_sweep_figures'
CONTROLLED = 'controlled_sweeps'
FOLLOWUP = 'selected_gap_followup'
X_LABELS = {'gap': 'Mean gap Δ = θ₁ − θ₂',
            'midpoint': 'Mean midpoint (θ₁ + θ₂)/2',
            'rho': 'Variance ratio ρ = σ₂²/σ₁²'}
DESCRIPTIONS = {
    'BB': 'The main figure varies the gap around midpoint 0.5 and shifts the midpoint at gap 0.2.',
    'NIG': 'The main figure varies the gap with equal weight on variance ratios 1/3, 1 and 3 and then varies the ratio at gap 0.3.',
}
MAIN_NAMES = {'BB': 'BB_gap_and_optimal_mean', 'NIG': 'NIG_gap_and_variance_ration'}
DISTRIBUTIONS = {
    'BB': [('center_0p5', 'BB_histogram_mid', 'means (0.6, 0.4)')],
    'NIG': [('rho_1over9', 'nig_tail_histogram_preview_2', 'variance ratio 1/9'),
            ('rho_9', 'nig_tail_histogram_preview', 'variance ratio 9')],
}


def verified_profiles(run):
    path = run/'analysis/axis_profiles.csv'
    completion = read(run/'analysis/completion.json')
    assert completion['verified_replication_ids'] and completion['verified_action_endpoints']
    assert digest(path) == completion['outputs'][path.name]
    return path, pd.read_csv(path)


def combined_profiles(family):
    initial, followup = study_path(family), followup_path(family)
    paths, frames = zip(verified_profiles(initial), verified_profiles(followup))
    configurations = [read(run/'protocol.json') for run in (initial, followup)]
    base, selected = configurations
    assert selected['fixed_gap'] == GAPS[family] and selected['parent_profile_sha256'] == digest(paths[0])
    for key in ('T', 'replications', 'policy_specs', 'formulation', 'library_sha256'):
        assert base[key] == selected[key]
    axis = AXES[family]
    rows = []
    for name, cfg, run, data in zip(('gap', axis), configurations, (initial, followup), frames):
        row = data[data.axis == name].sort_values('value').copy()
        assert len(row) == 11
        np.testing.assert_allclose(row.value, sorted(map(float, cfg['axes'][name])), atol=1e-15, rtol=0)
        row['fixed_gap'] = GAPS[family] if name != 'gap' else np.nan
        row['source_run'] = str(run.relative_to(ROOT))
        rows.append(row)
    return selected, pd.concat(rows, ignore_index=True), paths


def warmup_decomposition(family, frame):
    """Verify the deterministic warm-up cost against the saved final samples."""
    run = study_path(family)
    path = run/'analysis/regret_samples.npz'
    receipt = read(run/'analysis/completion.json')
    cfg = read(run/'protocol.json')
    assert digest(path) == receipt['outputs'][path.name]
    assert digest(run/'protocol.json') == receipt['protocol_sha256']
    with np.load(path, allow_pickle=False) as saved:
        assert list(saved['policies']) == POLICIES
        samples = dict(zip(saved['environment_ids'], saved['regret']))
    rows = []
    for value, environment_ids in cfg['axes']['gap'].items():
        delta = float(value)
        cost = cfg['policy_specs'][0]['G']*delta
        regret = np.stack([samples[key] for key in environment_ids])
        assert regret.shape == (len(environment_ids), cfg['replications'], 2)
        assert regret[:, :, 0].min() >= cost - 1e-12
        means = regret.mean(axis=(0, 1))
        medians = np.median(regret, axis=1).mean(axis=0)
        rows.append(dict(gap=delta, warmup_regret=cost, mpb_mean=means[0], ts_mean=means[1],
                         mpb_post_warmup_mean=means[0]-cost,
                         mpb_median=medians[0], ts_median=medians[1]))
    costs = pd.DataFrame(rows)
    original = frame[frame.axis == 'gap']
    np.testing.assert_allclose(costs.gap, original.value, rtol=0, atol=1e-12)
    np.testing.assert_allclose(costs.mpb_mean-costs.ts_mean, original.mean_difference, rtol=0, atol=1e-10)
    np.testing.assert_allclose(costs.mpb_median-costs.ts_median, original.median_difference, rtol=0, atol=1e-10)
    return costs, [path, run/'protocol.json']


def render(cfg, frame, costs, dest):
    family, gap = cfg['family'], cfg['fixed_gap']
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 8.1), layout='constrained')
    for row, (axis, values) in enumerate(frame.groupby('axis', sort=False)):
        x = values.value
        for col, metric in enumerate(METRICS):
            ax = axes[row, col]
            ax.plot(x, values[metric], 'o-', color=COLORS[0], lw=2 if row else 1.8,
                    ms=5 if row else 4)
            ax.fill_between(x, values[metric+'_low'], values[metric+'_high'], color=COLORS[0], lw=0, alpha=.17)
            ax.axhline(0, color='#777777', lw=.8, zorder=0)
            ax.set_title(['Mean performance', 'Median performance'][col], fontweight='bold')
            ylabel = ['Mean MPB − TS regret', 'MPB − TS median regret'][col]
            if col == 1 and values.n_environments.max() > 1:
                ylabel = 'Average cell-median difference'
            ax.set(xlabel=X_LABELS[axis], ylabel=ylabel)
            if axis in ('gap', 'rho'):
                ax.set_xscale('log')
            labels = [ratio_label(t) if axis == 'rho' else f'{t:g}' for t in x]
            ax.set_xticks(x, labels, rotation=90, fontsize=8.5)
            ax.minorticks_off()
            if axis == 'gap':
                other = costs['ts_mean' if col == 0 else 'ts_median']
                covered = costs.warmup_regret > other
                start = costs.loc[covered, 'gap'].min()
                assert costs.gap.ge(start).equals(covered)
                limits = ax.get_xlim()
                ax.axvspan(start, limits[1], color='#efd28d', alpha=.29, lw=0, zorder=-5)
                ax.set_xlim(limits)
            if axis == 'midpoint':
                # Stagger the endpoints where 0.125/0.14 and 0.86/0.875 are close.
                ticks = ax.get_xticklabels()
                ticks[0].set_y(-.05)
                ticks[-1].set_y(-.05)
    bottom = (f'Gap sweep centered at 0.5. Position sweep at Δ = {gap:g}.' if family == 'BB' else
              f'Gap sweep equally weights ρ = 1/3, 1 and 3. Ratio sweep at Δ = {gap:g}.')
    fig.suptitle(f'{family} two-arm sweeps\n{setting(cfg)} · {cfg["replications"]:,} paired replications per environment')
    fig.supxlabel(bottom+'\nBlue bands show pointwise 95% paired bootstrap intervals. Negative values favor MPB.\n'
                  'Amber marks tested gaps where the MPB warm-up cost alone exceeds the corresponding TS regret statistic.',
                  fontsize=9)
    save(fig, dest/MAIN_NAMES[family], vector=True)


def distribution_cases(family, cfg):
    followup = followup_path(family)
    analysis = followup/'analysis'
    done = read(analysis/'completion.json')
    assert done['verified_replication_ids'] and done['verified_action_endpoints']
    protocol = followup/'protocol.json'
    assert digest(protocol) == done['protocol_sha256']
    paths = [analysis/'regret_samples.npz', analysis/'policy_summary.csv']
    assert all(digest(path) == done['outputs'][path.name] for path in paths)
    with np.load(paths[0], allow_pickle=False) as saved:
        assert list(saved['policies']) == POLICIES
        values = dict(zip(saved['environment_ids'], saved['regret']))
    summary = pd.read_csv(paths[1]).set_index(['environment', 'policy'])
    bins = np.arange(0, round(cfg['T']*cfg['fixed_gap'])+5, 5)
    cases = {}
    for env in cfg['environments']:
        anchor = anchor_name(cfg, env)
        if not anchor:
            continue
        samples = values[env['id']]
        outcomes = summary.loc[env['id']].loc[POLICIES].rename(
            columns={'mean_regret': 'mean', 'median_regret': 'median', 'maximum_regret': 'maximum'})
        n = cfg['replications']
        assert samples.shape == (n, 2)
        np.testing.assert_array_equal(outcomes.n, [n, n])
        np.testing.assert_array_equal(outcomes['T'], [cfg['T'], cfg['T']])
        np.testing.assert_allclose(
            np.stack([samples.mean(axis=0), np.median(samples, axis=0), samples.max(axis=0)]).T,
            outcomes[['mean', 'median', 'maximum']], atol=1e-10, rtol=0)
        gap_millis = round(env['gap']*1000)
        pulls = np.rint(samples/env['gap']).astype(int)
        np.testing.assert_allclose(pulls*env['gap'], samples, atol=1e-10, rtol=0)
        counts = np.stack([np.histogram(x*gap_millis, bins=bins*1000)[0] for x in pulls.T])
        np.testing.assert_array_equal(counts.sum(axis=1), [n, n])
        cases[anchor] = (env, samples, counts, outcomes)
    assert set(cases) == {anchor for anchor, _, _ in DISTRIBUTIONS[family]}
    return bins, cases, [protocol, *paths]


def regret_histogram(cfg, env, bins, counts, outcomes, central_limit, central_upper, full_limit):
    """Render a central zoom and all observed outcomes on shared policy axes."""
    n = cfg['replications']
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.8), layout='constrained')
    for col, (policy, color) in enumerate(zip(POLICIES, ('#24699b', '#cf742e'))):
        central, full = axes[:, col]
        summary = outcomes.iloc[col]
        frequency = counts[col]/n
        nonempty = counts[col] > 0
        for ax in (central, full):
            edge = 'white' if ax is central else 'none'
            ax.bar(bins[:-1][nonempty], frequency[nonempty], width=5, align='edge',
                   color=color, alpha=.55, edgecolor=edge, linewidth=.3)
            ax.axvline(summary['mean'], color='#a73337', lw=1.8, zorder=4,
                       label=f'Mean = {summary["mean"]:.2f}')
            ax.axvline(summary['median'], color='#252525', lw=1.6, ls='--', zorder=4,
                       label=f'Median = {summary["median"]:.2f}')
            ax.set(xlabel='Final cumulative regret', ylabel='Replications per bin')
            ax.set_axisbelow(True)
            ax.grid(axis='y', alpha=.15)
        central.stairs(frequency, bins, color=color, lw=1)
        central.set(xlim=(0, central_limit), ylim=(0, central_upper))
        central.set_title(f'{"AB"[col]}  {policy} · central outcomes', loc='left', fontweight='bold', fontsize=11)
        central.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        central.yaxis.set_major_locator(MaxNLocator(6))
        central.legend(loc='upper right', fontsize=9, framealpha=.95)
        full.set(xlim=(0, full_limit), yscale='log', ylim=(.5/n, max(.5, central_upper)))
        full.set_title(f'{"CD"[col]}  {policy} · all outcomes, log frequency', loc='left',
                       fontweight='bold', fontsize=10.5)
        full.set_yticks([1/n, .001, .003, .01, .03, .1, .3],
                        [f'{100/n:.2f}%', '0.1%', '0.3%', '1%', '3%', '10%', '30%'])
        centers = (bins[:-1]+bins[1:])/2
        full.vlines(centers[nonempty], .5/n, frequency[nonempty], color=color, lw=.85, alpha=.70, zorder=2)
        rare = nonempty & (counts[col] <= 3)
        full.scatter(centers[rare], frequency[rare], s=19, color=color, linewidths=0, zorder=3)
        full.minorticks_off()
        full.xaxis.set_major_locator(MaxNLocator(6, integer=True))
        failures = int(summary.late_failure_count)
        full.text(.97, .95, f'Late failures = {failures}/{n:,} ({100*failures/n:.2f}%)\n'
                  f'Maximum regret = {summary.maximum:,.2f}',
                  transform=full.transAxes, ha='right', va='top', fontsize=9,
                  bbox=dict(facecolor='white', edgecolor='none', alpha=.94, pad=4))
    if cfg['family'] == 'BB':
        condition = f'(θ₁, θ₂) = ({env["theta"][0]:g}, {env["theta"][1]:g})'
    else:
        condition = f'(σ₁², σ₂²) = (1, {ratio_label(env["rho"])})'
    fig.suptitle(f'{cfg["family"]} regret distributions · Δ = {env["gap"]:g} · {condition}\n'
                 f'{setting(cfg)} · {n:,} paired replications', fontsize=12.5)
    fig.supxlabel(f'Frequencies, means and medians use all {n:,} runs. Bins have width 5. '
                  'Dots mark bins with up to three runs.\n'
                  'Top panels show at least 95% of each policy’s outcomes. '
                  f'Bottom panels end at {full_limit:,.1f} (observed maximum + 10).', fontsize=8.5)
    return fig


def render_distributions(family, cfg, dest):
    bins, cases, paths = distribution_cases(family, cfg)
    central_upper = 1.18*max(counts.max() for _, _, counts, _ in cases.values())/cfg['replications']
    for anchor, name, _ in DISTRIBUTIONS[family]:
        env, samples, counts, outcomes = cases[anchor]
        quantile = np.quantile(samples, .95, axis=0, method='inverted_cdf').max()
        # Use the right edge of the bin that contains the larger 95th percentile.
        central_limit = 5*(np.floor(quantile/5)+1)
        assert ((samples < central_limit).mean(axis=0) >= .95).all()
        full_limit = samples.max()+10
        fig = regret_histogram(cfg, env, bins, counts, outcomes, central_limit, central_upper, full_limit)
        save(fig, dest/name, vector=True)
    return paths


def prepare(family, distributions_only):
    cfg, frame, paths = combined_profiles(family)
    costs, cost_paths = warmup_decomposition(family, frame)
    dest = study_path(family).with_name('main_figures_20261126')/'analysis'
    dest.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                         'pdf.fonttype': 42, 'svg.fonttype': 'none'})
    name = MAIN_NAMES[family]
    if distributions_only:
        existing = read(dest/'provenance.json')
        unchanged = ['axis_profiles.csv', 'warmup_decomposition.csv', *[f'{name}.{ext}' for ext in ('png','svg','pdf')]]
        assert all(digest(dest/file) == existing['outputs'][file] for file in unchanged)
        assert all(digest(path) == existing['inputs'][str(path.relative_to(ROOT))] for path in (*paths, *cost_paths))
    else:
        render(cfg, frame, costs, dest)
        frame.to_csv(dest/'axis_profiles.csv', index=False)
        costs.to_csv(dest/'warmup_decomposition.csv', index=False)
    paths = (*paths, *cost_paths, *render_distributions(family, cfg, dest))
    atomic_json(dest/'provenance.json', dict(
        inputs={str(path.relative_to(ROOT)): digest(path) for path in paths},
        outputs={path.name: digest(path) for path in dest.iterdir() if path.name != 'provenance.json'},
        script_sha256=digest(__file__), new_simulations=0,
        top_row='Original gap sweep', bottom_row=f'Selected-gap follow-up at Δ = {GAPS[family]:g}'))
    return dest


def reserve_thesis_names(study, family):
    stems = [MAIN_NAMES[family], *[name for _, name, _ in DISTRIBUTIONS[family]]]
    reserved = {f'{name}.{ext}' for name in stems for ext in ('png','pdf','svg')}
    origins = study.get('presentation_origins', {})
    groups = [study['figures'], study['data'], study.get('diagnostics', []),
              *[section['figures'] for section in study.get('figure_sections', [])]]
    for entries in groups:
        for entry in entries:
            name, run = entry[:2]
            if run != MAIN and name in reserved:
                legacy = 'historical_'+name
                entry[0] = legacy
                if name in origins:
                    origins[legacy] = origins.pop(name)


def update_study(study, family, dest):
    study['runs'][MAIN] = str(dest.parent.relative_to(ROOT))
    study['description'] = (DESCRIPTIONS[family] +
                            ' Each environment uses 2,048 paired replications and 20,000 decisions.')
    study['update'] = '26 November 2026 · Updated main figures'
    script = f'scripts/{Path(__file__).name}'
    if script not in study['scripts']:
        study['scripts'].append(script)
    costs = pd.read_csv(dest/'warmup_decomposition.csv')
    warmup_dominates = costs[costs.warmup_regret > costs.ts_mean].gap
    study['findings'] = [
        study['findings'][0],
        read(followup_path(family)/'analysis/completion.json')['findings'][0],
        f'At tested gaps {warmup_dominates.min():g} through {warmup_dominates.max():g}, '
        'MPB’s compulsory warm-up cost exceeds Thompson Sampling’s mean regret over the whole horizon.',
    ]
    reserve_thesis_names(study, family)
    sections = study.get('figure_sections', [])
    followup_section = next(s for s in sections if s['id'] == 'selected-gap')
    followup_section['title'] = 'Comparison with the gap 0.05 sweep'
    outputs = read(dest/'provenance.json')['outputs']
    current_distributions = []
    for _, stem, case in DISTRIBUTIONS[family]:
        name = stem+'.png'
        rel = f'analysis/{name}'
        assert digest(dest/name) == outputs[name]
        current_distributions.append(
            [name, MAIN, rel, f'Final regret at gap {GAPS[family]:g} and {case}'])
    followup_section['figures'] = [r for r in followup_section['figures'] if not r[0].startswith('followup_distribution')]
    if not any(s['id'] == 'initial-controlled-sweeps' for s in sections):
        historical = [[('initial_'+name if name == 'sweep_mean_median_regret.png' else name), run, rel, label]
                      for name, run, rel, label in study['figures'] if run == CONTROLLED]
        assert len(historical) > 0
        sections.insert(sections.index(followup_section)+1, dict(
            id='initial-controlled-sweeps', title='Original fixed-gap figures',
            description='The first position or variance-ratio sweep used gap 0.05.',
            layout='figures-featured', figures=historical))
    main_name = MAIN_NAMES[family]
    study['figures'] = [
        [main_name+'.png', MAIN, f'analysis/{main_name}.png',
         f'Mean and median regret across the gap sweep and the fixed-gap sweep at Δ = {GAPS[family]:g}'],
        *current_distributions,
    ]
    previous = []
    for name, run, rel, label in study['data']:
        if run == MAIN:
            continue
        if run == CONTROLLED and name in ('sweep_axis_profiles.csv', 'sweep_mean_median_regret.svg'):
            name = 'initial_'+name
            label = 'Original '+label.lower()
        previous.append([name, run, rel, label])
    study['data'] = [
        ['sweep_axis_profiles.csv', MAIN, 'analysis/axis_profiles.csv', 'Main figure data and intervals'],
        ['warmup_decomposition.csv', MAIN, 'analysis/warmup_decomposition.csv', 'Warm-up and final regret by gap'],
        [main_name+'.svg', MAIN, f'analysis/{main_name}.svg', 'Main four-panel figure (SVG)'],
        [main_name+'.pdf', MAIN, f'analysis/{main_name}.pdf', 'Main four-panel figure (PDF)'],
        *[[stem+'.pdf', MAIN, f'analysis/{stem}.pdf', f'Distribution at {case} (PDF)']
          for _, stem, case in DISTRIBUTIONS[family]],
        *previous,
    ]


def publish(distributions_only=False):
    catalog = ROOT/'empirical_study/studies.json'
    studies = read(catalog)
    manifest_path = atlas.ATLAS/'build_manifest.json'
    manifest = read(manifest_path)
    sources = {family: prepare(family, distributions_only) for family in GAPS}
    for family, dest in sources.items():
        key = f'{family}_2_arm'
        study = studies[key]
        update_study(study, family, dest)
        assets = atlas.ATLAS/'assets'/key
        for name, run, rel, _ in atlas.exports(study):
            if run not in (MAIN, FOLLOWUP) and not name.startswith(('initial_', 'historical_')):
                continue
            source = ROOT/atlas.source(study, run, rel)
            shutil.copyfile(source, assets/name)
            manifest['exports'][f'assets/{key}/{name}'] = {
                'source': str(source.relative_to(ROOT)), 'sha256': digest(source)}
        atlas.organize(key, study)
        page = atlas.study_page(key, study, assets)
        LocalLinks(atlas.ATLAS).feed(page)
        (atlas.ATLAS/f'{key}.html').write_text(page)
    home = atlas.home_page(studies)
    LocalLinks(atlas.ATLAS).feed(home)
    (atlas.ATLAS/'index.html').write_text(home)
    atomic_json(catalog, studies)
    for path in [catalog, Path(__file__).resolve(), ROOT/'scripts/publish_two_arm_sweeps.py',
                 ROOT/'scripts/restyle_atlas_figures.py', ROOT/'empirical_study/atlas_figures.py']:
        manifest['inputs'][str(path.relative_to(ROOT))] = digest(path)
    atomic_json(manifest_path, manifest)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--distributions-only', action='store_true')
    publish(parser.parse_args().distributions_only)
