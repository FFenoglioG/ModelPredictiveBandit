"""Analyze the verified raw evaluations and export the thesis figures and notebooks."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from html import escape
import multiprocessing

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import nbformat as nb
import numpy as np
import pandas as pd
from scipy import stats

from mpb.investigation.bb_paper_report import ecdf, holm, mean_ci, save, upper_tail
from mpb.investigation.nig_grid81_retuning import open_raw, unpack_arrays
from mpb.investigation.nig_joint_tuning import receipt_read
from run_two_arm_sweeps import PARENTS, ROOT, atomic_json, digest, fingerprint, read, study_path

COLORS = ['#24699b', '#bf682d']
POLICIES = ['MPB', 'Thompson Sampling']
METRICS = ['mean_difference', 'median_difference']


def verify_receipt(raw, receipt, cfg, env, protocol_sha, selection_sha):
    assert receipt['raw_sha256'] == digest(raw)
    assert receipt['protocol_sha256'] == protocol_sha and receipt['selection_sha256'] == selection_sha
    assert receipt['environment'] == env['id'] and receipt['phase'] == 'evaluation'
    assert receipt['T'] == cfg['T'] and receipt['source_sha256'] == cfg['source_sha256']
    assert receipt['replay_verified']


def load_environment(cfg, out, env):
    protocol_sha, selection_sha = fingerprint(cfg), digest(out/'selection.json')
    folder = out/'evaluation/raw'/env['id']
    chunks = []
    if cfg['family'] == 'BB':
        for raw in sorted(folder.glob('*.npz')):
            row = read(raw.with_suffix('.json'))
            verify_receipt(raw, row, cfg, env, protocol_sha, selection_sha)
            assert row['cvs'] == [cfg['policy_specs'][0]['cv']] and row['include_ts']
            assert row['library_sha256'] == cfg['library_sha256']
            with np.load(raw, allow_pickle=False) as a:
                cp = a['observations']
                counts = a['counts']
                a0, b0 = env['prior']['alpha'], env['prior']['beta']
                weight = counts + np.array(a0) + np.array(b0)
                mean = (a['successes'] + a0) / weight
                uncertainty = np.sqrt(mean * (1 - mean) / (weight + 1))
                bonus = a['coefficient'][0, :, None] / np.sqrt(weight[0] + 1)
                gamma = bonus / uncertainty[0]
                fields = dict(actions=a['actions'], counts=counts, mean=mean, uncertainty=uncertainty,
                              bonus=bonus, gamma=gamma, perm=a['permutation'], q=a['q'][0],
                              objective=a['objective'][0], runtime=a['simulation_seconds'],
                              decision_time=a['decision_seconds'], calls=a['decision_calls'],
                              final_regret=np.asarray(row['final_regret']), rep=np.asarray(row['rep']))
                chunks.append({k: v[None] for k, v in fields.items()})
    else:
        for raw in sorted(folder.glob('*.npz.zst')):
            row = receipt_read(raw.with_suffix('.json.gz'))
            verify_receipt(raw, row, cfg, env, protocol_sha, selection_sha)
            assert row['specs'] == cfg['policy_specs'] and row['bytes_verified'] and row['action_pack_verified']
            with open_raw(raw) as packed:
                a = unpack_arrays(packed)
            cp = a['observations']
            stack = lambda key: np.stack([a[f'p{p}_{key}'] for p in range(2)], axis=1)
            states = stack('states')
            mean, weight, alpha, beta = (states[:, :, :, j] for j in range(4))
            sigma = np.sqrt(beta / (alpha - 1))
            bonus = a['p0_coefficient'][:, :, None] / np.sqrt(weight[:, 0])
            gamma = a['p0_coefficient'][:, :, None] / sigma[:, 0]
            counts = stack('counts')
            actions = np.unpackbits(stack('action_bits'), count=cfg['T'], axis=2, bitorder='little')
            chunks.append(dict(actions=actions, counts=counts, mean=mean, uncertainty=sigma/np.sqrt(weight),
                               bonus=bonus, gamma=gamma, perm=a['permutations'], q=a['p0_q'],
                               objective=a['p0_objective'], runtime=stack('simulation_seconds'),
                               decision_time=stack('decision_seconds'), calls=stack('decision_calls'),
                               final_regret=a['final_regret'], rep=a['replication_ids'], Z=a['p0_Z'],
                               solver_fallbacks=stack('solver_fallbacks'),
                               floor_counts=a['p0_mechanism_counts'][:, :, 1:].sum(axis=2)))
    data = {key: np.concatenate([c[key] for c in chunks]) for key in chunks[0]}
    np.testing.assert_array_equal(data.pop('rep'), np.arange(cfg['replications']))
    np.testing.assert_array_equal(data['actions'].sum(axis=-1), data['counts'][:, :, -1, 1])
    np.testing.assert_allclose(env['gap'] * data['actions'].sum(axis=-1), data.pop('final_regret'),
                               atol=1e-10, rtol=1e-12)
    return cp, data


def paired_stats(endpoint, rng, draws):
    diff = endpoint[:, 0] - endpoint[:, 1]
    mean, lo, hi = mean_ci(diff)
    sd = diff.std(ddof=1)
    comparison = dict(mean_difference=mean, mean_ci_low=lo, mean_ci_high=hi,
                      median_difference=np.median(endpoint[:, 0])-np.median(endpoint[:, 1]),
                      median_paired_difference=np.median(diff), win_probability=(diff < 0).mean(),
                      tie_probability=(diff == 0).mean(),
                      paired_standardized_effect=mean / sd if sd else np.nan,
                      p_value=stats.ttest_1samp(diff, 0).pvalue if sd else float(mean == 0),
                      ES90_difference=upper_tail(endpoint[:, 0])-upper_tail(endpoint[:, 1]))
    bootstrap = []
    for start in range(0, draws, 128):
        ix = rng.integers(len(diff), size=(min(128, draws-start), len(diff)))
        left, right = endpoint[ix, 0], endpoint[ix, 1]
        bootstrap.append(np.column_stack([(left-right).mean(axis=1),
                                           np.median(left, axis=1)-np.median(right, axis=1)]))
    boot = np.concatenate(bootstrap)
    comparison['median_ci_low'], comparison['median_ci_high'] = np.quantile(boot[:, 1], [.025, .975])
    return comparison, boot


def anchor_name(cfg, env):
    if env['gap'] == cfg['fixed_gap']:
        if cfg['family'] == 'BB' and env['midpoint'] == .5:
            return 'center_0p5'
        if cfg['family'] == 'NIG':
            return {1/9: 'rho_1over9', 9.: 'rho_9'}.get(env['rho'])
    return None


def analyze_environment(payload):
    cfg, out, env = payload
    cp, a = load_environment(cfg, out, env)
    r, T = cfg['replications'], cfg['T']
    warm = 2 * cfg['policy_specs'][0]['G']
    warm_index = np.searchsorted(cp, warm)
    assert cp[warm_index] == warm
    regret = env['gap'] * a['counts'][:, :, :, 1]
    endpoint = regret[:, :, -1]
    physical = a['perm'][:, None, None, :]
    means_ordered = np.take_along_axis(a['mean'], physical, axis=-1)
    correct = np.take_along_axis(physical, means_ordered.argmax(axis=-1)[..., None], axis=-1)[..., 0] == 0
    late = (a['actions'][:, :, -2000:] == 0).mean(axis=-1)
    final_choice = a['actions'][:, :, -1] == 0
    valid = cp < T
    next_correct = (a['actions'][:, :, cp[valid]] == 0).mean(axis=0)
    rng = np.random.default_rng([cfg['inference']['bootstrap_seed'], int(env['truth_id'][:8], 16)])
    paired, boot = paired_stats(endpoint, rng, cfg['inference']['bootstrap_draws'])
    difference = regret[:, 0] - regret[:, 1]
    diff_mean, diff_low, diff_high = mean_ci(difference, axis=0)
    summary, curves = [], []
    for p, name in enumerate(POLICIES):
        x = endpoint[:, p]
        mean, low, high = mean_ci(x)
        wrong = ~correct[:, p, warm_index]
        recovered = correct[:, p, warm_index:].any(axis=1)
        recovery = cp[warm_index + correct[:, p, warm_index:].argmax(axis=1)][wrong & recovered]
        row = dict(environment=env['id'], policy=name, n=r, T=T, mean_regret=mean,
                   mean_ci_low=low, mean_ci_high=high, median_regret=np.median(x),
                   sd_regret=x.std(ddof=1), ES90=upper_tail(x), maximum_regret=x.max(),
                   optimal_pull_fraction=a['counts'][:, p, -1, 0].mean()/T,
                   inferior_pull_fraction=a['counts'][:, p, -1, 1].mean()/T,
                   final_optimal_selection=final_choice[:, p].mean(),
                   optimal_uncertainty=a['uncertainty'][:, p, -1, 0].mean(),
                   inferior_uncertainty=a['uncertainty'][:, p, -1, 1].mean(),
                   final_identification=correct[:, p, -1].mean(),
                   initial_wrong_leaders=wrong.sum(), unrecovered=(wrong & ~recovered).sum(),
                   median_recovery_checkpoint=np.median(recovery) if len(recovery) else np.nan,
                   late_failure_count=(late[:, p] <= .1).sum(), late_failure_probability=(late[:, p] <= .1).mean(),
                   mean_seconds=a['runtime'][:, p].mean(), sd_seconds=a['runtime'][:, p].std(ddof=1),
                   total_seconds=a['runtime'][:, p].sum(),
                   mean_decision_seconds=a['decision_time'][:, p].sum()/a['calls'][:, p].sum())
        row.update({f'q{q}': np.quantile(x, q/100) for q in [10, 25, 50, 75, 90, 95]})
        if p == 0 and 'floor_counts' in a:
            row['mean_floor_binding'] = a['floor_counts'][:, -1].mean() / (T-warm)
        if 'solver_fallbacks' in a:
            row['solver_fallbacks'] = a['solver_fallbacks'][:, p].sum()
        summary.append(row)
        trajectory, trajectory_low, trajectory_high = mean_ci(regret[:, p], axis=0)
        curve = pd.DataFrame(dict(environment=env['id'], policy=name, t=cp,
                                  regret=trajectory, regret_low=trajectory_low, regret_high=trajectory_high,
                                  paired_difference=diff_mean, paired_low=diff_low, paired_high=diff_high,
                                  next_optimal=np.r_[next_correct[p], np.nan],
                                  leader_accuracy=correct[:, p].mean(axis=0)))
        for arm in range(2):
            for metric in ('counts', 'mean', 'uncertainty'):
                curve[f'{metric}_{arm+1}'] = a[metric][:, p, :, arm].mean(axis=0)
        if p == 0:
            planned = (cp >= warm) & valid
            for metric in ('bonus', 'gamma'):
                for arm in range(2):
                    curve.loc[planned, f'{metric}_{arm+1}'] = a[metric][:, planned, arm].mean(axis=0)
            for stage in range(2):
                curve.loc[planned, f'plan_optimal_{stage}'] = a['q'][:, planned, stage, 0].mean(axis=0)
            if 'Z' in a:
                curve.loc[planned, 'Z'] = a['Z'][:, planned].mean(axis=0)
        curves.append(curve)

    examples = []
    if anchor_name(cfg, env):
        endpoint_diff = difference[:, -1]
        for role, i in [('minimum', endpoint_diff.argmin()), ('maximum', endpoint_diff.argmax())]:
            divergent = np.flatnonzero(a['actions'][i, 0] != a['actions'][i, 1])
            later = divergent[divergent >= warm]
            first = int(later[0]) if len(later) else T
            record = dict(role=role, rep=int(i), first_post_warm_divergence=first,
                          difference=endpoint_diff[i], regret=regret[i], gap=env['gap'],
                          mean=a['mean'][i], counts=a['counts'][i], uncertainty=a['uncertainty'][i],
                          correct=correct[i], bonus=a['bonus'][i], gamma=a['gamma'][i], q=a['q'][i],
                          objective=a['objective'][i], next_arm=a['actions'][i][:, cp[valid]]+1)
            examples.append(record)
    return (env['id'], cp, endpoint, paired, boot, summary, pd.concat(curves, ignore_index=True), examples)


def profiles(cfg, paired, boot):
    rows = []
    for axis, groups in cfg['axes'].items():
        for value, ids in groups.items():
            draws = np.mean([boot[eid] for eid in ids], axis=0)
            row = dict(axis=axis, value=float(value), n_environments=len(ids))
            for j, metric in enumerate(METRICS):
                row[metric] = np.mean([paired.loc[eid, metric] for eid in ids])
                row[f'{metric}_low'], row[f'{metric}_high'] = np.quantile(draws[:, j], [.025, .975])
            rows.append(row)
    return pd.DataFrame(rows)


def setting(cfg):
    spec = cfg['policy_specs'][0]
    constants = (f'cv = {spec["cv"]:g}' if cfg['family'] == 'BB' else
                 f'c = {spec["c"]:g}, scale floor = {spec["sigma_floor"]:g}')
    return f'{constants}, N = {spec["N"]}, G = {spec["G"]} per arm, T = {cfg["T"]:,}'


def ratio_label(x):
    for anchor, label in [(1/9, '1/9'), (1/3, '1/3'), (.5, '1/2')]:
        if np.isclose(x, anchor):
            return label
    return f'{x:.3g}'


def mean_median_figure(cfg, frame, dest):
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 8.1), layout='constrained')
    xlabels = dict(gap='Mean gap Δ = θ₁ − θ₂', midpoint='Mean midpoint (θ₁ + θ₂)/2',
                   rho='Variance ratio ρ = σ₂²/σ₁²')
    for row, (axis, group) in enumerate(frame.groupby('axis', sort=False)):
        group = group.sort_values('value')
        x = group.value
        for col, metric in enumerate(METRICS):
            ax = axes[row, col]
            ax.plot(x, group[metric], 'o-', color=COLORS[0], lw=1.8, ms=4)
            ax.fill_between(x, group[f'{metric}_low'], group[f'{metric}_high'], color=COLORS[0], alpha=.17)
            ax.axhline(0, lw=.8, color='#777777', zorder=0)
            ax.set_title(['Mean performance', 'Median performance'][col], fontweight='bold')
            label = ['Mean MPB − TS regret', 'MPB − TS median regret'][col]
            if col == 1 and group.n_environments.max() > 1:
                label = 'Average cell-median difference'
            ax.set_ylabel(label)
            ax.set_xlabel(xlabels[axis])
            if axis in ('gap', 'rho'):
                ax.set_xscale('log')
            ax.set_xticks(x, [ratio_label(t) if axis == 'rho' else f'{t:g}' for t in x])
            ax.minorticks_off()
            if axis in ('gap', 'rho'):
                plt.setp(ax.get_xticklabels(), rotation=90, fontsize=8.5)
    first = 'Gap sweep centered at 0.5. Position sweep at Δ = 0.05.'
    if cfg['family'] == 'NIG':
        first = 'Gap sweep equally weights ρ = 1/3, 1 and 3. Ratio sweep at Δ = 0.05.'
    fig.suptitle(f'{cfg["family"]} two-arm sweeps\n{setting(cfg)} · {cfg["replications"]:,} paired replications per environment')
    fig.supxlabel(first+'\nShading shows pointwise 95% paired bootstrap intervals. Negative values favor MPB.', fontsize=9)
    save(fig, dest/'mean_median_regret', vector=True)


def case_label(cfg, env):
    label = f'Δ = {env["gap"]:g}, θ = ({env["theta"][0]:g}, {env["theta"][1]:g})'
    if cfg['family'] == 'NIG':
        label += f', ρ = {ratio_label(env["rho"])}'
    return label


def distribution_figure(cfg, env, x, dest, zoom):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), layout='constrained')
    n = len(x)
    cap = env['gap'] * cfg['T']
    bins = np.arange(0, cap+0.01, 5)
    for p, name in enumerate(POLICIES):
        y = x[:, p]
        color = COLORS[p]
        freq = np.histogram(y, bins=bins)[0] / n
        axes[0].stairs(freq, bins, color=color, label=name, lw=1.5)
        axes[0].axvline(np.median(y), color=color, ls='--', alpha=.8)
        values, counts = np.unique(y, return_counts=True)
        # Extend the final positive step up to the maximum observed regret.
        survival = np.r_[1, 1 - np.cumsum(counts[:-1])/n]
        axes[1].step(np.r_[0, values], np.r_[survival, .5/n], where='post', color=color, label=name)
    axes[0].set(xlim=(0, zoom), xlabel='Final regret', ylabel='Replications per bin', title='Central outcomes')
    axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[0].legend(fontsize=8)
    axes[1].set(xlim=(0, cap), ylim=(.85/n, 1.1), yscale='log', xlabel='Final regret',
                ylabel='Fraction exceeding regret', title='Full-range tail risk')
    axes[1].set_yticks([.001, .01, .1, 1.], ['0.1%', '1%', '10%', '100%'])
    diff = x[:, 0]-x[:, 1]
    ecdf(axes[2], diff, 'Paired effect', '#465b6d')
    axes[2].axvline(0, color='#777777', lw=.8)
    axes[2].set(xlabel='Final MPB − TS regret', title='Paired regret difference')
    axes[2].yaxis.set_major_formatter(PercentFormatter(1))
    fig.suptitle(f'{cfg["family"]} final regret · {case_label(cfg, env)}\n{n:,} paired replications')
    fig.supxlabel('Dashed lines show medians. The central view uses the full sample as its denominator.', fontsize=9)
    save(fig, dest/f'distribution_{anchor_name(cfg, env)}', vector=True)


def diagnostic_figures(cfg, env, cp, curves, examples, dest):
    name = anchor_name(cfg, env)
    fig, axes = plt.subplots(3, 3, figsize=(13, 9), layout='constrained')
    for p, (policy, frame) in enumerate(curves.groupby('policy', sort=False)):
        t = frame.t
        color = COLORS[p]
        axes[0, 0].plot(t, frame.regret, label=policy, color=color)
        axes[0, 0].fill_between(t, frame.regret_low, frame.regret_high, alpha=.15, color=color)
        axes[1, 0].plot(t, frame.next_optimal, color=color)
        axes[1, 1].plot(t, frame.leader_accuracy, color=color)
        for i, metric in enumerate(('counts', 'mean', 'uncertainty')):
            ax = [axes[1, 2], axes[2, 0], axes[2, 1]][i]
            for arm, style in [(1, '-'), (2, '--')]:
                ax.plot(t, frame[f'{metric}_{arm}'], style, color=color)
        if p == 0:
            axes[0, 1].plot(t, frame.paired_difference, color='#465b6d')
            axes[0, 1].fill_between(t, frame.paired_low, frame.paired_high, color='#465b6d', alpha=.15)
            for arm, style in [(1, '-'), (2, '--')]:
                axes[0, 2].plot(t, frame[f'gamma_{arm}'], style, color=color)
                axes[2, 2].plot(t, frame[f'bonus_{arm}'], style, color=color)
    axes[0, 0].legend(fontsize=8)
    axes[0, 1].axhline(0, color='#777777', lw=.8)
    for arm in range(2):
        axes[2, 0].axhline(env['theta'][arm], color='#818181', lw=.8)
    for ax, title in zip(axes.flat, ['Cumulative regret', 'Paired regret difference', 'MPB exploration coefficient γ',
                                  'Probability of optimal action', 'Probability of correct posterior leader', 'Cumulative pulls',
                                  'Posterior means', 'Posterior uncertainty', 'MPB exploration bonus']):
        ax.set(title=title, xlabel='Completed observations', xscale='symlog')
    fig.suptitle(f'{cfg["family"]} learning diagnostics · {case_label(cfg, env)}')
    fig.supxlabel('Solid lines show the optimal arm, dashed lines the inferior arm. Bands show pointwise 95% t intervals.', fontsize=9)
    save(fig, dest/f'diagnostics_{name}')

    fig, axes = plt.subplots(2, 3, figsize=(13, 6.5), layout='constrained')
    for row, example in enumerate(examples):
        for p, policy in enumerate(POLICIES):
            axes[row, 0].plot(cp, example['regret'][p], color=COLORS[p], label=policy)
            for arm, style in [(0, '-'), (1, '--')]:
                axes[row, 1].plot(cp, example['mean'][p, :, arm], style, color=COLORS[p])
        axes[row, 2].plot(cp, example['q'][:, 0, 0], label='First allocation', color='#24699b')
        axes[row, 2].plot(cp, example['q'][:, 1, 0], '--', label='Second allocation', color='#377c62')
        for ax, title in zip(axes[row], ['Cumulative regret', 'Posterior means', 'MPB allocation to optimal arm']):
            ax.set(title=title, xlabel='Completed observations', xscale='symlog')
            ax.axvline(example['first_post_warm_divergence'], color='#777777', lw=.8, ls=':')
        axes[row, 0].set_ylabel(f"{example['role'].capitalize()} paired difference\nΔR = {example['difference']:.2f}")
    axes[0, 0].legend(fontsize=8)
    axes[0, 2].legend(fontsize=8)
    fig.suptitle(f'{cfg["family"]} extreme paired trajectories · {case_label(cfg, env)}')
    fig.supxlabel('Dotted marks show the first post-warm-up action disagreement. Posterior trajectories are sampled at saved checkpoints.', fontsize=9)
    save(fig, dest/f'extremes_{name}')


def example_table(cfg, env, cp, examples):
    rows = []
    for ex in examples:
        previous = min(len(cp)-2, np.searchsorted(cp, ex['first_post_warm_divergence'], side='right')-1)
        for p, policy in enumerate(POLICIES):
            rows.append(dict(environment=env['id'], direction=ex['role'], replication=ex['rep'],
                             policy=policy, final_regret=ex['regret'][p, -1], paired_difference=ex['difference'],
                             final_inferior_pulls=ex['counts'][p, -1, 1],
                             first_post_warm_disagreement_after=ex['first_post_warm_divergence'],
                             inspected_checkpoint=cp[previous], next_arm=ex['next_arm'][p, previous],
                             posterior_mean_1=ex['mean'][p, previous, 0],
                             posterior_mean_2=ex['mean'][p, previous, 1],
                             posterior_sd_1=ex['uncertainty'][p, previous, 0],
                             posterior_sd_2=ex['uncertainty'][p, previous, 1],
                             gamma_1=ex['gamma'][previous, 0] if p == 0 else np.nan,
                             gamma_2=ex['gamma'][previous, 1] if p == 0 else np.nan,
                             bonus_1=ex['bonus'][previous, 0] if p == 0 else np.nan,
                             bonus_2=ex['bonus'][previous, 1] if p == 0 else np.nan,
                             first_allocation_arm_1=ex['q'][previous, 0, 0] if p == 0 else np.nan,
                             second_allocation_arm_1=ex['q'][previous, 1, 0] if p == 0 else np.nan,
                             planned_value=ex['objective'][previous] if p == 0 else np.nan))
    return rows


def study_text(cfg):
    first = ('The BB gap sweep centers means at 0.5, so both arms share variance (1 − Δ²)/4 at each gap. '
             'The position sweep moves the midpoint from 0.05 to 0.95 at Δ = 0.05. This changes the '
             'Bernoulli variances and the location of both means relative to the common prior.')
    prior = 'Both policies start from independent Beta(1, 1) priors.'
    acquisition = 'MPB uses the index μᵢ(x) + cv √[log(k+1)/(αᵢ(x)+βᵢ(x)+1)].'
    if cfg['family'] == 'NIG':
        first = 'The NIG means are (+Δ/2, −Δ/2) and variances are (1, ρ). The gap sweep equally weights ρ = 1/3, 1 and 3 at each gap. The ratio sweep keeps Δ = 0.05 and uses the historical nine ratios from 1/9 to 9 plus 1/2 and 2.'
        prior = 'Both policies start from independent NIG(0, 1, 3, 2) priors on the two arms.'
        acquisition = 'The MPB exploration coefficient is γᵢ(k,x) = c √log(k+1) Z(k)/σ̂ᵢ(x), with Z(k) = max(0.625, σ̂ₐ₍ₖ₎(x(k))) fixed throughout each solve and a(k) the real-state posterior-mean leader.'
    overview = (
        f'{first} The fixed gap was specified in advance to match the historical distribution examples.',
        f'Arm 1 is optimal. {prior} {acquisition} MPB optimizes both stages over the simplex and executes the arm with the largest first allocation. Its round-robin warm-up counts toward regret. Thompson Sampling has no forced warm-up.',
        f'Each environment uses {cfg["replications"]:,} fresh paired replications with common per-arm reward stacks and randomized arm labels. The fixed policies reuse the constants from the earlier studies. The comparison measures the full policies, including their initialization.',
        'For each profile point, the mean and median effects subtract the corresponding TS statistic within each environment, with equal weights across environments at that point. Intervals are pointwise 95% paired bootstrap intervals, stratified by environment. The CSV includes Holm-adjusted environment-level paired mean tests.',
    )
    return overview


def interpretation(cfg, frame, summary, anchors):
    paragraphs = []
    for axis, points in frame.groupby('axis', sort=False):
        label = {'gap': 'gap', 'midpoint': 'midpoint', 'rho': 'variance-ratio'}[axis]
        winning = (points.mean_difference < 0).sum()
        med_winning = (points.median_difference < 0).sum()
        lowest = points.loc[points.mean_difference.idxmin()]
        highest = points.loc[points.mean_difference.idxmax()]
        below = (points.mean_difference_high < 0).sum()
        above = (points.mean_difference_low > 0).sum()
        p = (f'In the {label} sweep, MPB had lower mean regret at {winning} of {len(points)} points '
             f'and lower median regret at {med_winning}. The mean MPB−TS difference ranged from '
             f'{lowest.mean_difference:+.2f} at {label} {lowest.value:.3g} to '
             f'{highest.mean_difference:+.2f} at {label} {highest.value:.3g}. '
             f'Pointwise mean intervals were fully below zero at {below} points and above zero at {above}.')
        paragraphs.append(p)
    largest = max(cfg['axes']['gap'], key=float)
    high_gap = summary[summary.environment.isin(cfg['axes']['gap'][largest])].groupby('policy')
    high_gap_means = high_gap.mean_regret.mean()
    warm_cost = cfg['policy_specs'][0]['G'] * float(largest)
    paragraphs.append(
        f'At Δ = {largest}, compulsory MPB warm-up contributes {warm_cost:g} regret per run. '
        f'Mean final regret was {high_gap_means["MPB"]:.2f} for MPB and '
        f'{high_gap_means["Thompson Sampling"]:.2f} for TS, so the warm-up cost alone exceeded the TS mean.')
    for env, cp, curves, examples, x in anchors:
        rows = summary[summary.environment == env['id']].set_index('policy').loc[POLICIES]
        mpb, ts = [rows.iloc[p] for p in range(2)]
        early = curves[(curves['policy'] == 'MPB') & (curves.t == 2*cfg['policy_specs'][0]['G'])].iloc[0]
        warm = 2*cfg['policy_specs'][0]['G']
        paragraphs.append(
            f'At {case_label(cfg, env)}, MPB and TS averaged {mpb.mean_regret:.2f} and {ts.mean_regret:.2f} regret '
            f'with medians of {mpb.median_regret:.2f} and {ts.median_regret:.2f}. The upper 10% averaged '
            f'{mpb.ES90:.2f} and {ts.ES90:.2f}. At decision {warm}, their mean regret difference was '
            f'{early.paired_difference:+.2f}. The worst paired MPB outcome had '
            f'{examples[1]["counts"][0,-1,1]:,} inferior pulls versus {examples[1]["counts"][1,-1,1]:,} for TS. '
            f'Across replications, {mpb.unrecovered} MPB and {ts.unrecovered} TS posterior leaders were wrong '
            f'at the common warm-up checkpoint and remained wrong at every subsequent saved checkpoint.')
    return paragraphs


def notebook(cfg, dest, anchors, paragraphs):
    overview = study_text(cfg)
    images = dict(profiles=['mean_median_regret.png'], distributions=[], diagnostics=[], extremes=[])
    for env, *_ in anchors:
        key = anchor_name(cfg, env)
        images['distributions'].append(f'distribution_{key}.png')
        images['diagnostics'].append(f'diagnostics_{key}.png')
        images['extremes'].append(f'extremes_{key}.png')
    md, code = nb.v4.new_markdown_cell, nb.v4.new_code_cell
    cells = [md(f'# {cfg["family"]} two-arm controlled sweeps\n\n{setting(cfg)}\n\n'+'\n\n'.join(overview)),
             code(f'''from pathlib import Path
import json
import pandas as pd
from IPython.display import Image, display

working = Path.cwd()
relative_report = Path({str(dest.parent.relative_to(ROOT))!r})
if (working / "axis_profiles.csv").is_file():
    analysis = working
else:
    analysis = next(root / relative_report for root in (working, *working.parents)
                    if (root / relative_report / "axis_profiles.csv").is_file())
protocol = json.loads((analysis.parent / "protocol.json").read_text())
envs = pd.DataFrame(protocol["environments"])
display(envs[["id", "theta", "variances", "gap", "midpoint", "rho"]])
profiles = pd.read_csv(analysis / "axis_profiles.csv")
pairs = pd.read_csv(analysis / "paired_effects.csv")
summary = pd.read_csv(analysis / "policy_summary.csv")
examples = pd.read_csv(analysis / "extreme_examples.csv")
def show(*names):
    for name in names:
        display(Image(filename=str(analysis / name)))'''),
             md('## Sensitivity to gap and environment'),
             code(f'show(*{images["profiles"]!r})\ndisplay(profiles.round(4))'),
             md('## Outcome distributions and paired effects\n\nThe tail view presents empirical exceedance over the full possible regret range. The paired ECDF uses MPB minus TS regret within each replication.'),
             code(f'show(*{images["distributions"]!r})\ndisplay(pairs.round(4))'),
             md('## Regret trajectory, action selection and belief evolution\n\nA posterior leader is correct when it names the true optimal arm. Label permutations resolve ties. Recovery is measured at saved checkpoints following the common warm-up checkpoint.'),
             code(f'show(*{images["diagnostics"]!r})'),
             md('## Failure analysis\n\nFor each illustrated environment, inspect the draws with the smallest and largest paired differences. The table includes each policy’s action, belief and available MPB plan at the last saved checkpoint before or at its first post-warm-up action disagreement.'),
             code(f'show(*{images["extremes"]!r})\ndisplay(examples.round(4))'),
             md('## Final regret, allocation, recovery and runtime\n\nNative simulation time and per-decision time come from the simulator. Parallel evaluation wall time appears in the run’s completion record.'),
             code('display(summary.round(4))'),
             md('## Interpretation\n\n'+'\n\n'.join(paragraphs))]
    nb.write(nb.v4.new_notebook(cells=cells, metadata=dict(kernelspec=dict(
        display_name='Python 3', language='python', name='python3'))), dest)


def html_report(cfg, dest, anchors, paragraphs):
    title = f'{cfg["family"]} two-arm controlled sweeps'
    sections = [f'<h1>{title}</h1><p>{escape(setting(cfg))}</p>',
                *(f'<p>{escape(p)}</p>' for p in study_text(cfg)),
                '<h2>Mean and median regret</h2><img src="mean_median_regret.png" alt="Mean and median regret effects across both sweeps">',
                '<p><a href="mean_median_regret.svg">Vector figure</a> · <a href="axis_profiles.csv">Profile data and intervals</a></p>',
                '<h2>Outcome distributions</h2>']
    for env, *_ in anchors:
        name = anchor_name(cfg, env)
        label = escape(case_label(cfg, env))
        sections += [f'<h3>{label}</h3><img src="distribution_{name}.png" alt="Final regret distribution at {label}">',
                     f'<p><a href="distribution_{name}.svg">Vector figure</a> · <a href="diagnostics_{name}.png">Learning diagnostics</a> · <a href="extremes_{name}.png">Extreme trajectories</a></p>']
    sections += ['<h2>Interpretation</h2>', *(f'<p>{escape(p)}</p>' for p in paragraphs),
                 '<h2>Notebook and data</h2>',
                 '<p><a href="report.ipynb">Analysis notebook</a> · <a href="policy_summary.csv">Final outcome and timing statistics</a> · <a href="paired_effects.csv">Paired effects</a> · <a href="curves.csv.gz">Trajectory summaries</a> · <a href="extreme_examples.csv">Example decisions</a> · <a href="regret_samples.npz">Paired endpoint samples</a> · <a href="../protocol.json">Frozen protocol</a></p>']
    body = '\n'.join(sections)
    dest.write_text(f'<!doctype html><html lang="en"><meta charset="utf-8"><title>{title}</title>'
                    '<style>body{font:16px/1.55 system-ui;max-width:1100px;margin:36px auto;padding:0 20px;color:#172331}'
                    'img{max-width:100%;display:block}h2{margin-top:2em}</style>\n'+body+'</html>\n')


def report(family, workers):
    out = study_path(family)
    cfg = read(out/'protocol.json')
    progress = read(out/'evaluation/progress.json')
    assert progress['status'] == 'complete'
    assert progress['completed'] == len(cfg['environments']) * cfg['replications']
    assert read(out/'selection.json')['protocol_sha256'] == fingerprint(cfg)
    dest = out/'analysis'
    dest.mkdir(exist_ok=True)
    environments = {e['id']: e for e in cfg['environments']}
    rows, pairs, boot, curves, anchors, endpoints, examples = [], [], {}, [], [], [], []
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        for eid, cp, endpoint, paired, b, summary, c, ex in pool.map(
                analyze_environment, ((cfg, out, env) for env in environments.values())):
            env = environments[eid]
            pairs.append(dict(environment=eid, gap=env['gap'], midpoint=env['midpoint'], rho=env['rho'], **paired))
            rows.extend(summary)
            curves.append(c)
            boot[eid] = b
            endpoints.append(endpoint)
            if ex:
                anchors.append((env, cp, c, ex, endpoint))
                examples.extend(example_table(cfg, env, cp, ex))
            print(f'{family} verified {len(endpoints)}/{len(environments)} environments', flush=True)
    paired = pd.DataFrame(pairs).set_index('environment')
    paired['p_holm'] = holm(paired.p_value)
    summary = pd.DataFrame(rows)
    frame = profiles(cfg, paired, boot)
    for table, filename in [(frame, 'axis_profiles.csv'), (paired.reset_index(), 'paired_effects.csv'),
                            (summary, 'policy_summary.csv'), (pd.concat(curves), 'curves.csv.gz'),
                            (pd.DataFrame(examples), 'extreme_examples.csv')]:
        table.to_csv(dest/filename, index=False)
    np.savez_compressed(dest/'regret_samples.npz', regret=np.stack(endpoints),
                        environment_ids=np.array(list(environments)), policies=np.array(POLICIES))
    paragraphs = interpretation(cfg, frame, summary, anchors)
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                         'pdf.fonttype': 42, 'svg.fonttype': 'none'})
    mean_median_figure(cfg, frame, dest)
    zoom = min(1000, 25*np.ceil(max(np.quantile(x, .9, axis=0).max() for *_, x in anchors)/25))
    for env, cp, c, ex, x in anchors:
        distribution_figure(cfg, env, x, dest, zoom)
        diagnostic_figures(cfg, env, cp, c, ex, dest)
    notebook(cfg, dest/'report.ipynb', anchors, paragraphs)
    html_report(cfg, dest/'report.html', anchors, paragraphs)
    atomic_json(dest/'completion.json', dict(
        completed_replications=progress['completed'], environment_count=len(environments),
        verified_raw_hashes=True, verified_replication_ids=True, verified_action_endpoints=True,
        protocol_sha256=digest(out/'protocol.json'), selection_sha256=digest(out/'selection.json'),
        analysis_code_sha256=digest(__file__), outputs={p.name: digest(p) for p in dest.iterdir() if p.is_file()
                                                       and p.name != 'completion.json'}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('family', choices=PARENTS)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    report(args.family, args.workers)
