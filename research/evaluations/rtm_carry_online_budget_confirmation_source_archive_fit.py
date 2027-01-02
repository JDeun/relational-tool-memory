"""R5670. Learn joint fault probabilities with only some of the historical links opened."""

from math import comb

import numpy as np
import rtm_carry_online_budget_confirmation_source_cause_score as previous
import torch
from torch import nn

old = previous.old
check, source = old.check, old.source
REG = "c18f306c93d0f74d6692876f16b98fb6bc74ae3d"
LOCK = "4dab0dd7d5c7b065b6af1e2a28ea064fe97b1c56552781493d676ce3367c931d"
DEST = check.ROOT / "rtm-autoresearch-5670-confirmation-source-archive_fit.json"
RAW = DEST.with_suffix(".npz")
SEEDS = (567000, 567001, 567002)
N = 16
STEPS = 800
FIELDS = old.FIELDS


def grid(n=N):
    return np.array(
        [
            (k, a, x, c, z)
            for k in range(n + 1)
            for a in range(k + 1)
            for x in range(a + 1)
            for c in range(n - k + 1)
            for z in range(c + 1)
        ],
        dtype=np.int64,
    )


def features(states, n=N):
    k, a, x, c, z = states.T
    if not ((x >= 0) & (x <= a) & (a <= k) & (z >= 0) & (z <= c) & (c <= n - k)).all():
        raise ValueError("Invalid observed counts")
    return np.stack((k, x, a - x, z, c - z), axis=-1) / n


def binom(n, p, k):
    n, k = np.broadcast_arrays(n, k)
    c = np.fromiter(
        (comb(int(i), int(j)) for i, j in zip(n, k, strict=True)), float, len(k)
    )
    return c * p**k * (1 - p) ** (n - k)


def population(states, worlds, n=N):
    if not np.array_equal(states, grid(n)) or not (
        worlds.ndim == 2 and worlds.shape[1] == 4 and (worlds > 0).all()
    ):
        raise ValueError("Expected all states and positive event probabilities")
    np.testing.assert_allclose(worlds.sum(1), 1, rtol=0, atol=1e-12)
    k, a, x, c, z = states.T
    m = worlds[:, 1:3].sum(1, keepdims=True)
    t, v = worlds[:, 2:3] / m, worlds[:, 3:4] / (1 - m)
    likelihood = binom(n, m, k) * binom(a, t, x) * binom(c, v, z)
    weights = likelihood / ((k + 1) * (n - k + 1))
    np.testing.assert_allclose(weights.sum(1), 1.0, rtol=0, atol=1e-12)
    joint = (weights.T @ worlds) / len(worlds)
    np.testing.assert_allclose(joint.sum(0), worlds.mean(0), rtol=0, atol=1e-12)
    if not (joint > 0).all():
        raise ArithmeticError("Unreachable training state")
    return joint, joint / joint.sum(1, keepdims=True)


def endpoints(states, post, counts, marginal, full):
    where = {tuple(s): j for j, s in enumerate(states)}
    mismatch, opened = [], []
    for both_good, drift, link, both in counts:
        k = drift + link
        mismatch.append(where[k, 0, 0, 0, 0])
        opened.append(where[k, k, link, both_good + both, both])
    errors = []
    for idx, ref in ((mismatch, marginal), (opened, full)):
        np.testing.assert_allclose(post[idx], ref, atol=1e-12, rtol=0)
        errors.append(float(np.abs(post[idx] - ref).max()))
    return errors


def model(seed):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(5, 32), nn.GELU(), nn.Linear(32, 4)).double()


def train(seed, x, mass):
    net = model(seed)
    opt = torch.optim.Adam(net.parameters(), lr=0.02)
    history = []
    for _ in range(STEPS):
        opt.zero_grad(set_to_none=True)
        loss = -(mass * net(x).log_softmax(-1)).sum()
        loss.backward()
        opt.step()
        history.append(loss.detach().item())
    with torch.no_grad():
        p = net(x).softmax(-1).numpy()
    if not np.isfinite(history).all() or not (p > 0).all():
        raise ArithmeticError("Invalid training")
    return (
        p,
        np.asarray(history),
        {k: v.detach().numpy() for k, v in net.state_dict().items()},
    )


def report():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    source.prev.verify(previous.DEST, LOCK)
    source.prev.verify(old.DEST, previous.LOCK)
    states = grid()
    assert states.shape == (20349, 5)
    with np.load(old.RAW) as f:
        worlds = f["worlds"]
        np.testing.assert_array_equal(worlds, old.law.worlds(old.TRAIN_M, old.TRAIN_TV))
        joint, exact = population(states, worlds)
        errors = endpoints(states, exact, f["counts"], f["marginal"], f["full"])
    samples = features(states)
    x, mass = map(torch.from_numpy, (samples, joint))
    raw = {"states": states, "worlds": worlds, "joint": joint, "exact": exact}
    probs, logs = [], []
    for i, seed in enumerate(SEEDS):
        p, loss, params = train(seed, x, mass)
        raw.update({f"s{i}_" + k: v for k, v in params.items()})
        probs.append(p)
        logs.append(loss)
        print("seed", seed, "last step", loss[-1], flush=True)
    raw["prediction"] = np.stack(probs)
    raw["loss"] = np.stack(logs)

    def ce(p):
        return -(joint * np.log(p)).sum((-1, -2))

    doc = {
        "run": 5670,
        "registration": REG,
        "source": LOCK,
        "training": previous.LOCK,
        "seeds": SEEDS,
        "steps": STEPS,
        "fields": FIELDS,
        "endpointMax": errors,
        "stateCount": len(states),
        "exactCE": float(ce(exact)),
        "learnedCE": ce(raw["prediction"]).tolist(),
        "axes": {
            "states": "state (K,a,x,c,z)",
            "worlds": "world cell",
            "joint": "state cell",
            "exact": "state cell",
            "prediction": "seed state cell",
            "loss": "seed step",
            "endpointMax": "none all",
        },
    }
    return doc, raw


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    source.store_results(
        *report(), DEST, ("run", "registration", "source", "seeds", "fields", "steps")
    )
