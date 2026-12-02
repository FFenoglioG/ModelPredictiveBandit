"""Plot gap and optimal-mean profiles from the completed BB article study.

No simulations or tuning. Each point equally weights cells on the other axis.
Median effects are cellwise differences of marginal medians, then averaged.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys

os.environ.setdefault('MPLCONFIGDIR', '/private/tmp/bb-article-axis-profiles-mpl')
os.environ.setdefault('MPLBACKEND', 'Agg')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from mpb.investigation.bb_cv_heatmap import (
    atomic_json, digest, fingerprint, is_grid, seed_words,
    selection_for_evaluation, verify_frozen,
)

DEFAULT = ROOT / 'results/bb_cv_heatmap/20261102_T20000'
POLICIES = ['MPB_selected', 'MPB_cv0.5', 'TS']
METRICS = ['mean_difference', 'average_cell_median_difference']


def load_endpoints(out, cfg, completion, selection):
    """Check seed-table endpoints against saved receipts and published tables."""
    analysis = out / 'analysis'
    envs = sorted((e for e in cfg['environments'] if is_grid(e)),
                  key=lambda e: (e['theta'][0], e['theta'][0] - e['theta'][1]))
    env_ids = [e['id'] for e in envs]
    assert len(envs) == 42 and len({e['truth_id'] for e in envs}) == 42
    metadata = []
    for e in envs:
        tag, = [t for t in e['memberships'] if t['block'] == 'heatmap']
        assert e['M'] == 2 and e['prior'] == dict(alpha=[1., 1.], beta=[1., 1.])
        np.testing.assert_allclose(e['theta'], [tag['level'], tag['level'] - tag['gap']])
        metadata.append(dict(environment=e['id'], theta_1=tag['level'], gap=tag['gap'],
                             theta_2=e['theta'][1], truth_id=e['truth_id']))
    metadata = pd.DataFrame(metadata)
    seeds = pd.read_csv(analysis / 'seed_level.csv',
                        usecols=['environment', 'replication', 'policy', 'final_regret'])
    seeds = seeds[seeds.environment.isin(env_ids)]
    assert len(seeds) == len(envs) * cfg['replications'] * len(POLICIES)
    assert not seeds.duplicated(['environment', 'replication', 'policy']).any()
    index = pd.MultiIndex.from_product([env_ids, range(cfg['replications'])],
                                      names=['environment', 'replication'])
    pivot = seeds.pivot(index=['environment', 'replication'], columns='policy',
                        values='final_regret').reindex(index=index, columns=POLICIES)
    values = pivot.to_numpy().reshape(len(envs), cfg['replications'], len(POLICIES))
    assert np.isfinite(values).all() and (values >= 0).all()

    # The original completed analysis verified raw payload hashes and actions.
    # Here verify every reused endpoint and its pairing against its saved receipt.
    receipts = json.loads((out / 'evaluation/receipts.json').read_text())
    lookup = {eid: i for i, eid in enumerate(env_ids)}
    env_lookup = {e['id']: e for e in envs}
    seen = set()
    for receipt in receipts:
        eid = receipt['environment']
        if eid not in lookup:
            continue
        rep = receipt['rep']
        assert (eid, rep) not in seen and 0 <= rep < cfg['replications']
        assert receipt['phase'] == 'evaluation' and receipt['T'] == cfg['T']
        assert receipt['cvs'] == [selection['selected_cv'], cfg['planning']['reference_cv']]
        assert receipt['include_ts'] and receipt['replay_verified']
        assert receipt['protocol_sha256'] == completion['protocol_sha256']
        assert receipt['selection_sha256'] == completion['selection_sha256']
        assert receipt['bank_seed_words'] == seed_words(cfg, 'evaluation', env_lookup[eid], rep, 0)
        np.testing.assert_allclose(values[lookup[eid], rep], receipt['final_regret'],
                                   rtol=1e-13, atol=1e-12)
        seen.add((eid, rep))
    assert len(seen) == len(envs) * cfg['replications']
    del receipts

    summary = pd.read_csv(analysis / 'policy_summary.csv').set_index(['environment', 'policy'])
    for i, eid in enumerate(env_ids):
        for p, policy in enumerate(POLICIES):
            s = summary.loc[(eid, policy)]
            assert s['n'] == cfg['replications'] and s['T'] == cfg['T']
            x = values[i, :, p]
            np.testing.assert_allclose([x.mean(), np.median(x), x.std(ddof=1),
                                       *np.quantile(x, [.1, .25, .5, .75, .9, .95])],
                                      [s['mean'], s['median'], s['std'],
                                       *s[['q10', 'q25', 'q50', 'q75', 'q90', 'q95']]],
                                      rtol=1e-12, atol=1e-12)
    pairs = pd.read_csv(analysis / 'paired_comparisons.csv')
    pairs = pairs[pairs.contrast == 'selected_vs_TS'].set_index('environment').loc[env_ids]
    effects = np.column_stack(((values[:, :, 0] - values[:, :, 2]).mean(axis=1),
                               np.median(values[:, :, 0], axis=1) -
                               np.median(values[:, :, 2], axis=1)))
    np.testing.assert_allclose(effects, pairs[['mean_difference', 'median_difference']],
                               rtol=1e-12, atol=1e-12)
    return values, metadata, effects, len(seen)


def profiles(values, metadata, effects, cfg, draws, bootstrap_seed):
    """Paired resampling within independently simulated, fixed grid cells."""
    levels = dict(gap=cfg['grid']['gaps'], theta_1=cfg['grid']['levels'])
    groups = {key: [np.flatnonzero(np.isclose(metadata[key], x)) for x in xs]
              for key, xs in levels.items()}
    for key, cells in groups.items():
        assert all(len(ids) == len(values) // len(levels[key]) for ids in cells)
        np.testing.assert_array_equal(np.sort(np.concatenate(cells)), np.arange(len(values)))
    bootstrap = {key: np.zeros((draws, len(xs), 2)) for key, xs in levels.items()}
    full_grid_boot = np.zeros((draws, 2))
    rng = np.random.default_rng(bootstrap_seed)
    n = values.shape[1]
    for e, cell in enumerate(values):
        # The same indices select MPB and TS; distinct environments are independent.
        ix = rng.integers(n, size=(draws, n))
        mpb, ts = cell[ix, 0], cell[ix, 2]
        boot = np.column_stack(((mpb - ts).mean(axis=1),
                                np.median(mpb, axis=1) - np.median(ts, axis=1)))
        full_grid_boot += boot / len(values)
        for key, cells in groups.items():
            j, = [j for j, ids in enumerate(cells) if e in ids]
            bootstrap[key][:, j] += boot / len(cells[j])
        if (e + 1) % 14 == 0:
            print(f'Bootstrap: {e + 1}/{len(values)} grid cells', flush=True)
    frames = {}
    for key, xs in levels.items():
        np.testing.assert_allclose(bootstrap[key].mean(axis=1), full_grid_boot, atol=1e-12)
        rows = []
        for j, (x, ids) in enumerate(zip(xs, groups[key])):
            row = dict(axis=key, value=x, other_axis_cells=len(ids),
                       replications_per_cell=n, policy='MPB_selected', cv=.375)
            for k, metric in enumerate(METRICS):
                row[metric] = float(effects[ids, k].mean())
                lo, hi = np.quantile(bootstrap[key][:, j, k], [.025, .975])
                row[metric + '_ci_low'], row[metric + '_ci_high'] = float(lo), float(hi)
            rows.append(row)
        frames[key] = pd.DataFrame(rows)
        np.testing.assert_allclose(frames[key][METRICS].mean(), effects.mean(axis=0), atol=1e-12)
    return frames


def render(frames, cfg, destination):
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.right': False, 'svg.fonttype': 'none', 'pdf.fonttype': 42})
    color = '#24699b'
    heading = (f'BB: cv = 0.375, N = {cfg["planning"]["N"]}, T = {cfg["T"]:,}, '
               f'{cfg["replications"]:,} paired replications per cell')
    footer = ('Equal weight over the other axis: 7 optimal means (top), 6 gaps (bottom). '
              'Median = average of within-cell median differences.\n'
              'Shading: pointwise 95% paired, stratified bootstrap intervals; '
              'negative regret differences favor MPB.')

    def plot_row(axes, key):
        frame = frames[key]
        for k, ax in enumerate(axes):
            metric = METRICS[k]
            ax.plot(frame.value, frame[metric], 'o-', color=color, lw=1.8, ms=4,
                    label='Tuned MPB: cv = 0.375, G = 10')
            ax.fill_between(frame.value, frame[metric + '_ci_low'], frame[metric + '_ci_high'],
                            color=color, alpha=.17, lw=0)
            ax.axhline(0, color='#777777', lw=.8, zorder=0)
            ax.set_title(['Mean performance', 'Median performance'][k], fontweight='bold')
            ax.set_ylabel(['Mean MPB − TS regret', 'Average cell-median difference'][k])
            ax.set_xlabel('Mean gap Δ = θ₁ − θ₂' if key == 'gap' else 'Optimal mean θ₁')
            if key == 'gap':
                ax.set_xscale('log')
            ax.minorticks_off()
            ax.set_xticks(frame.value, [f'{v:g}' for v in frame.value], fontsize=9)
        axes[0].legend(fontsize=8, loc='best', framealpha=.94)

    fig, axes = plt.subplots(2, 2, figsize=(11.6, 8.1), layout='constrained')
    plot_row(axes[0], 'gap')
    plot_row(axes[1], 'theta_1')
    fig.suptitle(heading, fontsize=13)
    fig.supxlabel(footer, fontsize=8.1)
    for extension in ['png', 'pdf', 'svg']:
        fig.savefig(destination / f'gap_and_optimal_mean.{extension}', dpi=220, bbox_inches='tight')
    fig.savefig(destination / 'gap_and_optimal_mean_preview.png', dpi=120, bbox_inches='tight')
    plt.close(fig)
    return heading, footer


def main(out=DEFAULT, draws=2000):
    if draws < 100:
        raise ValueError('At least 100 bootstrap draws required')
    out = Path(out).resolve()
    cfg = verify_frozen(ROOT, out)
    selection = selection_for_evaluation(out, cfg)
    assert (selection['selected_cv'], cfg['planning']['N'], cfg['planning']['G'],
            cfg['T'], cfg['replications']) == (.375, 2, 10, 20000, 1024)
    analysis = out / 'analysis'
    completion = json.loads((analysis / 'completion.json').read_text())
    assert completion['status'] == 'complete' and completion['validation']['status'] == 'passed'
    assert completion['protocol_sha256'] == fingerprint(cfg)
    assert completion['selection_sha256'] == digest(out / 'selection.json')
    progress = json.loads((out / 'evaluation/progress.json').read_text())
    assert progress['status'] == 'complete' and progress['completed'] == 62 * cfg['replications']
    inputs = [out / 'protocol.json', out / 'selection.json', out / 'evaluation/receipts.json',
              out / 'evaluation/progress.json', analysis / 'seed_level.csv',
              analysis / 'completion.json', analysis / 'policy_summary.csv',
              analysis / 'paired_comparisons.csv']
    before = {str(p.relative_to(out)): digest(p) for p in inputs}
    for filename in ['policy_summary.csv', 'paired_comparisons.csv']:
        assert before['analysis/' + filename] == completion['artifact_sha256'][filename]
    values, metadata, effects, contexts = load_endpoints(out, cfg, completion, selection)
    bootstrap_seed = cfg['inference']['bootstrap_seed'] + 1001
    frames = profiles(values, metadata, effects, cfg, draws, bootstrap_seed)
    destination = analysis / 'axis_profiles'
    destination.mkdir(parents=True, exist_ok=True)
    for key, frame in frames.items():
        frame.to_csv(destination / f'by_{key}.csv', index=False)
    cells = metadata.copy()
    cells[METRICS] = effects
    cells.to_csv(destination / 'cell_effects.csv', index=False)
    np.savez_compressed(destination / 'regret_endpoints.npz', regret=values,
                        environment_ids=metadata.environment.to_numpy(dtype=str),
                        policies=np.array(POLICIES), replications=np.arange(cfg['replications']))
    heading, footer = render(frames, cfg, destination)
    caption = (heading + '. Independent Beta(1,1) priors for both policies. '
        'Top row: gap, equally averaged over all seven optimal means. '
        'Bottom row: optimal mean theta_1, equally averaged over all six gaps. '
        'Each marginal uses every cell of the original 42-cell uniform-prior grid. '
        'Left: mean final cumulative pseudo-regret difference, MPB minus TS. '
        'Right: difference of marginal medians within each cell, then arithmetic average; '
        'this is neither a pooled median difference nor a median of paired differences. '
        f'Bands are pointwise 95% percentile intervals from {draws:,} bootstrap draws, '
        'resampling matched policy endpoints together within each independently simulated '
        'fixed environment. They describe simulation uncertainty for this finite grid '
        'and are not simultaneous bands or environment-population intervals. '
        'MPB receives ten observations per arm, counted in the budget and regret; '
        'TS has no forced initialization. The coefficient was frozen using separate '
        'calibration seeds. These are descriptive marginal views and can conceal '
        'interactions or opposite effects in individual cells. '
        'Bernoulli observation variance theta_i(1-theta_i) is determined by the means, '
        'so the bottom row uses the actual independent grid axis theta_1. '
        'No new simulations, tuning, or seed selection.')
    (destination / 'caption.txt').write_text(caption + '\n')
    shutil.copy2(Path(__file__), destination / 'plot_source.py')
    assert before == {str(p.relative_to(out)): digest(p) for p in inputs}
    outputs = ['gap_and_optimal_mean.' + ext for ext in ['png', 'pdf', 'svg']]
    outputs += ['by_gap.csv', 'by_theta_1.csv', 'cell_effects.csv', 'regret_endpoints.npz',
                'caption.txt', 'plot_source.py', 'gap_and_optimal_mean_preview.png']
    atomic_json(destination / 'provenance.json', dict(
        status='complete', new_simulations=0, new_tuning=False, all_seeds_retained=True,
        grid_cells=42, independent_grid_truths=42, paired_context_endpoints_checked=contexts,
        raw_payloads='Verified by the original completed study; no raw payload reread in this figure task.',
        checks=['Frozen protocol/source/selection verified; original summary hashes verified.',
                'Every endpoint and evaluation bank seed checked against saved context receipt.',
                'Every cell mean, SD, median and six quantiles checked against published summaries.',
                'Cell mean and marginal-median effects checked against original paired comparisons.',
                'Both axis averages reproduce full-grid effects, for point and bootstrap estimates.',
                'All input hashes unchanged after figure generation.'],
        selected_cv=.375, N=2, G=10, T=20000, replications_per_cell=1024,
        bootstrap_seed=bootstrap_seed, bootstrap_draws=draws,
        title=heading, footer=footer, caption=caption,
        estimand='Equal-cell arithmetic averages; median effect is within-cell marginal-median difference.',
        source_sha256=digest(Path(__file__)), input_sha256=before,
        artifact_sha256={name: digest(destination / name) for name in outputs}))
    print(json.dumps(dict(status='complete', figure=str(destination / outputs[0]),
                          new_simulations=0, paired_contexts_checked=contexts)), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT, help='Completed BB study directory')
    parser.add_argument('--bootstrap-draws', type=int, default=2000)
    args = parser.parse_args()
    main(args.output, args.bootstrap_draws)
