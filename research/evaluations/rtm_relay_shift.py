"""Independent relay populations with stale audit sources and logged training probes."""

import numpy as np
from rtm_relay_protocol import TEST, TRAIN, Evidence
from rtm_relay_world import Probe, World


def fresh_seed(rep, domain):
    """Domains are train, test, training probes, batches, and initialization."""
    if rep not in (1, 2) or domain not in range(5):
        raise ValueError("Unknown repetition or shift experiment domain")
    return 498301001 + (rep - 1) * 10000 + domain * 100


def _historical(current, task, rng):
    # The two low bits independently mark which stage has stale audit evidence.
    stale = (task[:, None] & np.array([1, 2])) != 0
    alternative = (current + rng.integers(1, 3, size=current.shape)) % 3
    return np.where(stale, alternative, current)


def _quality(tags, preferred):
    return np.where(
        preferred[:, :, None] == np.arange(3),
        np.array([0.96, 0.89, 0.94, 0.98])[tags, None],
        np.array([0.28, 0.47, 0.39, 0.34])[tags, None],
    )


def fresh(rep, train):
    """Keep present-day reports fixed in law across all four historical shifts."""
    rng = np.random.default_rng(fresh_seed(rep, 0 if train else 1))
    n = TRAIN if train else TEST
    left = rng.integers(0, 4, n)
    right = (left + rng.integers(1, 4, n)) % 4 if train else left.copy()
    tags = np.stack((left, right), axis=1)
    h0 = rng.integers(3, size=n)
    h1 = np.where(rng.random(n) < 0.74, h0, rng.integers(3, size=n))
    current = np.stack((h0, h1), axis=1)
    rates = _quality(tags, current)[:, [0, 0, 1, 1, 1, 1], :]
    truth = rng.integers(4, size=(n, 6))
    reports = (
        truth[:, :, None]
        + (rng.random((n, 6, 3)) >= rates) * rng.integers(1, 4, size=(n, 6, 3))
    ) % 4

    task = rng.permutation(np.arange(n) % 4)
    if train:
        task[task != 3] = 0
    past = _historical(current, task, rng)
    audit = (rng.random((n, 2, 3)) < _quality(tags, past)).astype(int)
    return World(Evidence(tags, reports, audit), truth, task, rng.integers(0, 6, n))


def sample_training_checks(world, rep):
    """Log one uniformly selected real probe per off-diagonal training episode."""
    tags = world.evidence.tags
    if len(tags) != TRAIN or np.any(tags[:, 0] == tags[:, 1]):
        raise ValueError("Only training episodes can supply logged probes")
    rng = np.random.default_rng(fresh_seed(rep, 2))
    action = rng.integers(0, 6, size=len(tags))
    observed = np.empty_like(action)
    for i, (row, choice) in enumerate(zip(world.truth, action, strict=True)):
        observed[i] = Probe(row)(int(choice))
    return action, observed
