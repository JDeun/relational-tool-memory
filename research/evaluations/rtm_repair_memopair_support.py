"""Isolate the simulated damage from the policy that sees only corrupted profiles."""

import numpy as np
from rtm_repair_memofollow_direct import _unit


def simulate(bank, queries, truth, damage):
    if (
        truth.shape != (80, 8)
        or damage.shape != (128, 2)
        or (damage[:, 0] == damage[:, 1]).any()
    ):
        raise ValueError("Invalid archive or corruption")
    vec = _unit(np.vstack([bank, queries]).astype(float))
    vec -= vec[:80].mean(0)
    vec[np.linalg.norm(vec, axis=1) <= 1e-12] = 0
    vec = _unit(vec)
    sim = vec[80:] @ vec[:80].T
    hist = np.broadcast_to(truth, (128, 80, 8)).astype(int)
    hist[np.arange(128)[:, None], sim.argmax(1)[:, None], damage] ^= 1
    return sim, hist


def table():
    q, a, b = (np.arange(8)[:, None] >> np.arange(2, -1, -1) & 1).T
    return np.stack((1 - q, q, 1 - a, a, 1 - b, b, a ^ b, 1 ^ a ^ b))


def infer(sim, observed):
    """No clean history, index, family metadata, damage location or test label."""
    if (
        sim.shape != (len(sim), 80)
        or not np.isfinite(sim).all()
        or observed.shape != (*sim.shape, 8)
        or not np.isin(observed, (0, 1)).all()
    ):
        raise ValueError("Malformed evidence")
    rules = table()
    distance = (observed[:, :, None] != rules).sum(-1)
    ties = distance == distance.min(2, keepdims=True)
    r = np.arange(len(sim))
    j = sim.argmax(1)
    mask = ties[r, j].copy()
    mass = np.exp(16 * sim) / ties.sum(2)

    def diagnostic(weights):
        diff = np.abs(weights @ (2 * rules - 1)) / weights.sum(1, keepdims=True) / 2
        return (diff <= diff.min(1, keepdims=True) + 1e-12).argmax(1)

    choice = diagnostic((mass[:, :, None] * ties).sum(1))
    audit = diagnostic(mask)

    def peak(matches, penalty=True):
        cost = np.log(matches.sum(2).clip(min=1)) / 16 if penalty else 0
        return np.where(matches, (sim - cost)[:, :, None], -2.0).max(1)

    peaks = [peak(ties), peak(ties, False)]
    ties[r, j] = False
    peaks.append(peak(ties))
    for ans in range(2):
        loss = distance[r, j] + 9 * (rules[:, audit].T != ans)
        ties[r, j] = loss == loss.min(1, keepdims=True)
        peaks.append(peak(ties))
    return {
        "mask": mask,
        "choice": choice,
        "pastChoice": audit,
        "peaks": np.stack(peaks, 1),
    }
