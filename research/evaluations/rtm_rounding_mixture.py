"""R5779. Discover temporal components without access to individual regime labels."""

from time import perf_counter

import numpy as np
import rtm_rounding_limit as limits
import torch
from rtm_carry_online_budget_confirmation_source_frontier import store_results
from torch import nn

trial = limits.trial
score = trial.score
exp = score.exp
data = exp.data
REG = "7bb1c31181f1c58d395547153efabcd4bb68bab9"
DEST = limits.DEST.with_name("rtm-autoresearch-5779-rounding-mixture.json")
ARMS = (
    "joint",
    "prior",
    "shuffled",
    "prefix",
    *exp.ARMS[:8],
    "relation",
    "plain",
    "mlp",
    "known49",
    "oldRelation",
    "oldPlain",
)
SEEDS = (57791, 57792, 57793)
KEYS = (
    "run",
    "registration",
    "seeds",
    "arms",
    "policySource",
    "epochs",
    "steps",
    "slots",
)
N = 512


def new_schedule(rng, n):
    t = np.arange(33)
    paths = []
    for i in range(4):
        lo = rng.uniform(0.35, 0.60, (n, 1))
        hi = rng.uniform(0.93, 1.00, (n, 1))
        up = rng.integers(2, size=(n, 1))
        first = np.where(up, lo, hi)
        last = np.where(up, hi, lo)
        if i == 0:
            theta = np.zeros(33)
        elif i == 1:
            theta = t >= rng.integers(12, 31, size=(n, 1))
        elif i == 2:
            theta = (t / 32) ** 2
        else:
            theta = (t >= rng.integers(4, 13, size=(n, 1))) & (
                t < rng.integers(21, 32, size=(n, 1))
            )
        paths.append(first + (last - first) * theta)
    return np.concatenate(paths)


def histories():
    codes = data.signatures()
    rng = np.random.default_rng(577901)
    train = data.observe(rng, data.schedule(rng, 2048), codes)
    train = train[rng.permutation(len(train))]
    rng = np.random.default_rng(577902)
    x = data.observe(rng, new_schedule(rng, N)[:, :32], codes)
    x = x[rng.permutation(len(x))]
    bad, corrected = data.revision(x)
    rng = np.random.default_rng(577903)
    order = np.stack([rng.permutation(32) for _ in x])
    return train, (x, bad, corrected), order


def responsibilities(x, theta, mix):
    if theta.shape[1] != x.shape[1] or len(theta) != len(mix):
        raise ValueError("History and component widths differ")
    if not ((theta > 0) & (theta < 1)).all() or not (mix > 0).all():
        raise ValueError("Degenerate component")
    likelihood = x @ np.log(theta).T + (1 - x) @ np.log1p(-theta).T + np.log(mix)
    unnorm = np.exp(likelihood - likelihood.max(1, keepdims=True))
    return unnorm / unnorm.sum(1, keepdims=True)


def mixture(train, seed, prefix=False, slots=13, steps=60):
    if train.shape[1] != 33 or not np.isin(train, [0, 1]).all():
        raise ValueError("Expected 33 binary observations")
    values = train.astype(float)
    x = values[:, :32] if prefix else values
    initial = np.random.default_rng(seed).choice(len(x), slots, replace=False)
    theta = np.where(x[initial] == 1, 0.90, 0.25)
    mass = np.full(slots, 1 / slots)
    for _ in range(steps):
        w = responsibilities(x, theta, mass)
        support = w.sum(0)
        mass = (1 + support) / (len(x) + slots)
        theta = (1 + w.T @ x) / (support[:, None] + 2)
    if prefix:
        w = responsibilities(x, theta, mass)
        end = (1 + w.T @ values[:, 32]) / (2 + w.sum(0))
        theta = np.column_stack([theta, end])
    return theta, mass


def predict(x, models, order):
    values = x[:, :, 8].astype(float)
    (theta, mass), (early, prior) = models
    w = responsibilities(values, theta[:, :32], mass)
    shuffled = values[np.arange(len(values))[:, None], order]
    shuffled_p = responsibilities(shuffled, theta[:, :32], mass) @ theta[:, 32]
    prefix = responsibilities(values, early[:, :32], prior) @ early[:, 32]
    return np.stack(
        [w @ theta[:, 32], np.full(len(x), mass @ theta[:, 32]), shuffled_p, prefix]
    ), w


def mlp(x, y, seed):
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(32, 13), nn.Tanh(), nn.Linear(13, 1))
    assert sum(p.numel() for p in model.parameters()) == 443
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
    order = torch.Generator().manual_seed(seed)
    for _ in range(12):
        for idx in torch.randperm(len(x), generator=order).split(256):
            optimizer.zero_grad(set_to_none=True)
            logits = model(x[idx, :, 8])[:, 0]
            nn.functional.binary_cross_entropy_with_logits(logits, y[idx]).backward()
            optimizer.step()
    return model.eval()


@torch.no_grad()
def evaluate(x, order, models, neural):
    mixture_p, posterior = predict(x, models, order)
    a, b, small, old_a, old_b = neural
    z = torch.from_numpy(x).float()
    logits = [
        a(z, True)[0],
        b(z, False)[0],
        small(z[:, :, 8])[:, 0],
        old_a(z, True)[0],
        old_b(z, False)[0],
    ]
    p = torch.stack(logits).sigmoid().numpy()
    known = limits.posteriors(x)[0]
    return np.vstack([mixture_p, data.direct(x), p[:3], known, p[3:]]), posterior


def fit_and_replay(seed, train, variants, order, old):
    x = torch.from_numpy(train[:, :32].copy()).float()
    y = torch.from_numpy(train[:, 32, 8]).float()
    t0 = perf_counter()
    joint = mixture(train[:, :, 8], seed)
    t1 = perf_counter()
    prefix = mixture(train[:, :, 8], seed, True)
    t2 = perf_counter()
    a = exp.fit(x, y, seed, True)[0]
    t3 = perf_counter()
    b = exp.fit(x, y, seed, False)[0]
    t4 = perf_counter()
    small = mlp(x, y, seed)
    t5 = perf_counter()
    print(
        "train seconds",
        seed,
        *np.round(np.diff([t0, t1, t2, t3, t4, t5]), 4),
        flush=True,
    )
    nets = (a, b, small, exp.reload(old[0]), exp.reload(old[1]))
    outputs = [evaluate(v, order, (joint, prefix), nets) for v in variants]
    p, w = map(np.stack, zip(*outputs, strict=True))
    return {
        "pred": p,
        "latent": w,
        "component": np.stack([joint[0], prefix[0]]),
        "mixture": np.stack([joint[1], prefix[1]]),
        "recurrent": np.stack([exp.flatten(a), exp.flatten(b)]),
        "mlp": exp.flatten(small),
    }


def report():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    previous = data.base.pred.locked(exp.DEST, score.SHA)
    second = data.base.pred.locked(trial.pack.DEST, trial.INPUTS)
    train, variants, order = histories()
    first = exp.unique_rows(previous["trainX"]) | exp.unique_rows(previous["x"])
    old = first | exp.unique_rows(second["x"][:10240])
    new = exp.unique_rows(train[:, :32]) | exp.unique_rows(variants[0])
    assert len(old) == 20480 and len(new) == 10240 and not new & old
    results = [
        fit_and_replay(s, train, variants, order, w)
        for s, w in zip(SEEDS, previous["weights"], strict=True)
    ]
    raw = {k: np.stack([row[k] for row in results]) for k in results[0]}
    prob, post = raw.pop("pred"), raw.pop("latent")
    costs = data.policy_cost()
    decisions = data.select(prob, costs)
    assert prob.shape == (3, 3, len(ARMS), 2048)
    for j, (p, w, c, h) in enumerate(
        (
            ("probabilities", "posterior", "choices", "x"),
            ("badProbabilities", "badPosterior", "badChoices", "badX"),
            (
                "restoredProbabilities",
                "restoredPosterior",
                "restoredChoices",
                "restoredX",
            ),
        )
    ):
        raw.update({p: prob[:, j], w: post[:, j], c: decisions[:, j], h: variants[j]})
    raw.update(train=train, permutation=order, policyCosts=costs)
    error = max(float(np.abs(v[:, 0] - v[:, 2]).max()) for v in (prob, post))
    changed = (np.abs(prob[:, 0, 0] - prob[:, 1, 0]) > 1e-8).sum(-1)
    switches = (decisions[:, 0, 0] != decisions[:, 1, 0]).sum(-1)
    verified = bool(
        error <= 1e-8
        and changed.all()
        and np.array_equal(decisions[:, 0], decisions[:, 2])
    )
    return {
        "run": 5779,
        "registration": REG,
        "seeds": SEEDS,
        "arms": ARMS,
        "policySource": score.SHA,
        "epochs": 12,
        "steps": 60,
        "slots": 13,
        "overlap": 0,
        "changed": changed.tolist(),
        "switches": switches.tolist(),
        "maxError": error,
        "verified": verified,
        "axes": "train=8192,33,9; x=2048,32,9; component=seed,joint or prefix,slot,time; mixture=seed,joint or prefix,slot; posterior=seed,history,slot; probabilities and choices=seed,arm,history",
    }, raw


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    store_results(*report(), DEST, KEYS)
