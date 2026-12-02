"""Exact conditioned planning for convex two-arm NIG checkpoint indices."""

import numpy as np


def check_convexity(mu, kappa, empirical, coefficient):
    positive = 0.75 * coefficient[:, None] * np.sqrt(kappa)
    negative = 2 * kappa * (empirical - mu)
    margin = positive - negative
    if np.any(margin < 1e-12 * (1 + np.abs(positive) + np.abs(negative))):
        raise ValueError("Checkpoint failed the convexity certificate")
    return margin


def indices_at(mu, kappa, empirical, coefficient, allocations):
    kappa = kappa[:, :, None]
    posterior = mu[:, :, None] + allocations * (empirical - mu)[:, :, None] / (kappa + allocations)
    bonus = coefficient[:, None, None] / np.sqrt(kappa + allocations)
    return posterior, bonus


def conditioned_values(mu, kappa, empirical, coefficient, horizon):
    """Return maxima on q0,i >= q0,j, and the all-vertex index array.

    Each allocation row is a convex coordinate. The endpoints of the first
    row's restricted interval are a pure pull and a half allocation. With
    either endpoint fixed, the remaining rows can attain their maximum at
    vertices. The value for a fixed final count depends only on the per-arm
    sums of acquired indices.
    """
    posterior, bonus = indices_at(mu, kappa, empirical, coefficient, np.arange(horizon))
    indices = posterior + bonus
    sums = np.concatenate((np.zeros_like(indices[:, :, :1]), np.cumsum(indices, axis=2)), axis=2)
    totals = sums[:, 0] + sums[:, 1, ::-1]
    pure = np.column_stack((totals[:, 1:].max(axis=1), totals[:, :-1].max(axis=1)))

    posterior, bonus = indices_at(mu, kappa, empirical, coefficient, np.arange(horizon - 1) + 0.5)
    halves = np.concatenate((np.zeros_like(indices[:, :, :1]), np.cumsum(posterior + bonus, axis=2)), axis=2)
    split = 0.5 * indices[:, :, 0].sum(axis=1) + (halves[:, 0] + halves[:, 1, ::-1]).max(axis=1)
    return np.maximum(pure, split[:, None]), indices


def rounded_completion(indices, first, second, prefix):
    """Maximize the native solver's left-associative binary64 objective."""
    rows, _, horizon = indices.shape
    last = horizon - first
    row = np.empty((last + 1, rows))
    row[second] = prefix
    for j in range(second + 1, last + 1):
        row[j] = row[j - 1] + indices[:, 1, j - 1]
    best = row[last].copy()
    for i in range(first + 1, horizon - second + 1):
        next_index = indices[:, 0, i - 1]
        row[second] += next_index
        for j in range(second + 1, horizon - i + 1):
            row[j] = np.maximum(row[j] + next_index, row[j - 1] + indices[:, 1, j - 1])
        best = np.maximum(best, row[horizon - i])
    return best


def rounded_first_values(indices):
    return np.column_stack((
        rounded_completion(indices, 1, 0, indices[:, 0, 0]),
        rounded_completion(indices, 0, 1, indices[:, 1, 0]),
    ))


def rounded_plan(indices):
    """Recover the lexicographically first maximizing plan for one state."""
    indices = indices[None, :, :]
    target = rounded_first_values(indices).max()
    counts = [0, 0]
    prefix = 0.0
    plan = []
    for _ in range(indices.shape[-1]):
        candidate = prefix + indices[0, 0, counts[0]]
        first = rounded_completion(indices, counts[0] + 1, counts[1], candidate)[0] == target
        arm = 0 if first else 1
        plan.append(arm)
        prefix += indices[0, arm, counts[arm]]
        counts[arm] += 1
    np.testing.assert_equal(prefix, target)
    return np.array(plan)
