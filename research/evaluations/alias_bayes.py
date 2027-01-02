"""Bayesian alias matching with a uniform old bijection and at most one swap."""

import itertools
from functools import cache

import numpy as np


@cache
def permutations(n):
    """Read-only [P,n] array in lexicographic order, from aliases to roles."""
    if n < 2:
        raise ValueError("A transposition needs two aliases")
    orders = np.array(list(itertools.permutations(range(n))), dtype=np.intp)
    orders.flags.writeable = False
    return orders


@cache
def _previous(n):
    """Index each current order's possible predecessors, unchanged first."""
    orders = permutations(n)
    index = {tuple(row): i for i, row in enumerate(orders)}
    columns = [np.arange(len(orders))]
    for i, j in itertools.combinations(range(n), 2):
        swapped = orders.copy()
        swapped[:, [i, j]] = orders[:, [j, i]]
        columns.append([index[tuple(row)] for row in swapped])
    return np.column_stack(columns)


def _observations(old, recent):
    old, recent = np.asarray(old), np.asarray(recent)
    if old.ndim != 4 or recent.ndim != 4 or old.shape[::2] != recent.shape[::2]:
        raise ValueError(
            "Expected [batch,time,aliases,roles] with matching batch and alias counts"
        )
    for x in (old, recent):
        if x.shape[-2] != x.shape[-1] or not np.all((x == 0) | (x == 1)):
            raise ValueError("Each observation must be a square binary matrix")
    return old, recent


def _log_weights(size, swap):
    weights = np.full(size, swap / (size - 1), dtype=np.float64)
    weights[0] = 1.0 - swap
    with np.errstate(divide="ignore"):
        return np.log(weights)


def _log_likelihood(x, rate, orders):
    fraction = x.mean(axis=-1, keepdims=True, dtype=np.float64)
    with np.errstate(divide="ignore"):
        scores = np.log((1.0 - rate) * x.astype(np.float64) + rate * fraction)
    # Canonical summation order keeps relabeling and within-phase reordering neutral.
    table = np.sort(scores, axis=1).sum(axis=1)
    selected = table[:, np.arange(orders.shape[1]), orders]
    return np.sort(selected, axis=-1).sum(axis=-1)


def _log_joint(old, recent, rate, swap):
    old, recent = _observations(old, recent)
    if not (0 <= rate <= 1 and 0 <= swap <= 1):
        raise ValueError("Expected probabilities in [0,1]")
    n = old.shape[-1]
    orders, previous = permutations(n), _previous(n)
    weights = _log_weights(previous.shape[1], swap)
    result = np.empty((len(old), len(orders)), dtype=np.float64)
    for start in range(0, len(old), 512):
        batch = slice(start, start + 512)
        before = _log_likelihood(old[batch], rate, orders)
        options = before[:, previous] + weights
        log_prior = np.logaddexp.reduce(np.sort(options, axis=-1), axis=-1)
        result[batch] = (
            log_prior
            + _log_likelihood(recent[batch], rate, orders)
            - np.log(len(orders))
        )
    return result


def evidence(old, recent, rate, swap):
    """Marginal observation probability [batch] with the uniform prior included."""
    joint = _log_joint(old, recent, rate, swap)
    return np.exp(np.logaddexp.reduce(np.sort(joint, axis=1), axis=1))


def posterior(old, recent, rate, swap):
    """Current assignment probabilities [batch,P] given only the two logs."""
    return _normalize(_log_joint(old, recent, rate, swap))


def posterior_mixture(old, recent, params):
    """Marginalize episode reliability before normalization, including its evidence."""
    params = np.asarray(params, dtype=np.float64)
    if (
        params.shape != (2, 3)
        or np.any(params[:, 0] < 0)
        or not np.isclose(params[:, 0].sum(), 1)
    ):
        raise ValueError(
            "Expected two [weight, rate, swap] rows with normalized weights"
        )
    with np.errstate(divide="ignore"):
        terms = [
            np.log(weight) + _log_joint(old, recent, rate, swap)
            for weight, rate, swap in params
        ]
    return _normalize(np.logaddexp(*terms))


def _normalize(joint):
    best = joint.max(axis=1, keepdims=True)
    if not np.isfinite(best).all():
        raise ValueError("Zero evidence for at least one history")
    shifted = np.exp(joint - best)
    return shifted / np.sort(shifted, axis=1).sum(axis=1, keepdims=True)


def _matches(x, hypotheses):
    """Count matches by multiplicity k=1..n-1 for each latent assignment."""
    n = x.shape[-1]
    sizes = x.sum(axis=-1)
    if np.any(sizes == 0):
        raise ValueError("No role explains a logged event")
    matched = np.empty((*hypotheses.shape[:2], n - 1), dtype=np.float64)
    batch = np.arange(len(x))[:, None, None]
    for k in range(1, n):
        table = np.sum(x * (sizes == k)[..., None], axis=1)
        matched[..., k - 1] = table[batch, np.arange(n), hypotheses].sum(axis=-1)
    return matched, np.count_nonzero(sizes < n, axis=(1, 2))


def fit(old, recent, truth):
    """32-step MAP EM. Only current assignment labels are used, on training rows."""
    params = _fit(old, recent, truth, np.array([[1.0, 0.20, 0.50]]))
    return float(params[0, 1]), float(params[0, 2])


def fit_mixture(old, recent, truth):
    """32-step MAP EM over two hidden reliability classes and previous mappings."""
    initial = np.array([[0.5, 0.06, 0.65], [0.5, 0.38, 0.15]])
    return _fit(old, recent, truth, initial)


def _fit(old, recent, truth, params):
    old, recent = _observations(old, recent)
    n = old.shape[-1]
    orders = permutations(n)
    truth = np.asarray(truth)
    if (
        not len(old)
        or truth.shape != (len(old),)
        or truth.dtype.kind not in "iu"
        or np.any(truth < 0)
        or np.any(truth >= len(orders))
    ):
        raise ValueError("Expected one valid permutation index per training row")
    # Given the current label, all earlier candidates differ by at most one swap.
    past, old_count = _matches(old, orders[_previous(n)[truth]])
    known, new_count = _matches(recent, orders[truth, None])
    matched = past + known
    observations = old_count + new_count
    mass = np.arange(1, n, dtype=np.float64) / n
    for _ in range(32):
        # The per-event log(k/n) is constant across classes. The log(rate)
        # baseline for each informative event must stay in the class likelihood.
        rate = params[:, 1, None]
        match_prob = 1 - rate + rate * mass
        log_ratio = np.log(match_prob / (rate * mass))
        priors = np.stack([_log_weights(past.shape[1], swap) for swap in params[:, 2]])
        log_w = (
            np.einsum("bhk,ck->bch", matched, log_ratio)
            + observations[:, None, None] * np.log(rate)
            + np.log(params[:, 0, None])
            + priors
        )
        w = np.exp(log_w - log_w.max(axis=(1, 2), keepdims=True))
        w /= w.sum(axis=(1, 2), keepdims=True)
        cases = w.sum(axis=2)
        totals = cases.sum(axis=0)
        events = cases.T @ observations
        matches = np.einsum("bch,bhk->ck", w, matched)
        # Mismatches require replacement. A matched event may also be a replacement.
        kept = (matches * (1 - rate) / match_prob).sum(axis=1)
        # Independent Beta(2,2) MAP estimates. All-ones events give no information.
        params[:, 0] = (totals + 1) / (len(old) + len(params))
        params[:, 1] = (events - kept + 1) / (events + 2)
        params[:, 2] = (w[:, :, 1:].sum(axis=(0, 2)) + 1) / (totals + 2)
    return params
