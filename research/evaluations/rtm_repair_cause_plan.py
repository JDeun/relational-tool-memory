"""R6367. Learn to weight competing causes and choose one disambiguating input."""

from itertools import combinations

import numpy as np
import rtm_repair_cause_data as data
import torch
from rtm_prefix_locks import PINS
from torch import nn

io = data.io
DEST = data.file(6367, "plan")
SEEDS = (636402, 636403)
TEST = 636404
UNIT = np.eye(4, dtype=np.int8)
PAIRS = np.array([UNIT[a] + UNIT[b] for a, b in combinations(range(4), 2)])
TERMS = np.concatenate([UNIT, PAIRS]).repeat(2, 0)
BASE = np.arange(20) % 2
TRIAL = (UNIT @ TERMS.T) % 2 ^ BASE
SIZES = TERMS.sum(-1)
PRIOR = np.where(SIZES == 1, 0.5 / 8, 0.5 / 12)
CONDITIONS = ("single", "parity", "stale", "conjunction")


def world(seed, training=False, n=None):
    """Generate a simulator and a separate observation packet."""
    rng = np.random.default_rng(seed)
    if training:
        group = np.zeros(n, dtype=int)
        single = rng.integers(2, size=n).astype(bool)
        good = rng.integers(2, size=n).astype(bool)
    else:
        n = 6 * 4 * 64
        group = np.tile(np.arange(4).repeat(64), 6)
        single = (group == 0) | ((group == 2) & (rng.integers(2, size=n) == 1))
        good = group != 2
    reliability = np.where(good, 0.8, 0.2)
    parity = PAIRS[rng.integers(6, size=n)]
    linear = UNIT[rng.integers(4, size=n)]
    mask = np.where(single[:, None], linear, parity)
    reverse = rng.integers(2, size=n)
    split = rng.integers(6, size=n)
    train_x = PAIRS[split]
    past = np.stack(
        [np.zeros_like(train_x), np.ones_like(train_x), train_x, 1 - train_x], 1
    )
    # PAIRS is lexicographic. Complementary indices sum to five.
    options = np.flatnonzero((PAIRS @ PAIRS.T).ravel() == 1).reshape(6, 4) % 6
    target = PAIRS[options[split, rng.integers(4, size=n)]]
    if (past == target[:, None]).all(-1).any():
        raise ValueError("Non-held context")

    def route(bits):
        z = (bits * mask[:, None]).sum(-1)
        return np.where(group[:, None] == 3, z == 2, z % 2) ^ reverse[:, None]

    truth = route(target[:, None])[:, 0]
    recorded = route(past) ^ (rng.random((n, 4)) < 0.1)
    episode = truth ^ (rng.random(n) >= reliability)
    count = rng.binomial(4, reliability)
    packet = {
        "past": past,
        "recorded": recorded,
        "target": target,
        "episode": episode,
        "count": count,
    }
    hidden = {
        "truth": truth,
        "group": group,
        "result": route(UNIT[None]),
        "mask": mask,
        "base": reverse,
    }
    return packet, hidden


def evidence(packet):
    past = (packet["past"] @ TERMS.T) % 2 ^ BASE
    target = (packet["target"] @ TERMS.T) % 2 ^ BASE
    agreement = (past == packet["recorded"][..., None]).sum(1)
    memory = target == packet["episode"][:, None]
    return target, agreement, memory


def exact(packet, with_memory=True):
    _, k, match = evidence(packet)
    posterior = PRIOR * (9.0**k)
    if with_memory:
        good = 1 / (1 + 4.0 ** (4 - 2 * packet["count"]))
        reliability = (0.2 + 0.6 * good)[:, None]
        posterior *= np.where(match, reliability, 1 - reliability)
    return posterior / posterior.sum(-1, keepdims=True)


def inputs(packet, keep):
    _, k, match = evidence(packet)
    a = np.asarray(keep).reshape(-1, 1)
    q = (packet["count"][:, None] - 2) / 2
    m = (2 * match.astype(float) - 1) * a
    return torch.tensor(
        np.stack(np.broadcast_arrays((k - 2) / 2, SIZES - 1, m, q * a, q * m), -1),
        dtype=torch.float32,
    )


def fit(seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 10)
    net = nn.Sequential(nn.Linear(5, 16), nn.Tanh(), nn.Linear(16, 1))
    opt = torch.optim.Adam(net.parameters(), lr=0.01)
    pack, hidden = world(seed + 20, True, 32768)
    keep = rng.integers(3, size=32768) != 0
    x = inputs(pack, keep)
    outcome = torch.from_numpy(evidence(pack)[0]).float()
    truth = torch.tensor(hidden["truth"], dtype=torch.float32)
    losses = []
    for ix in np.arange(32768).reshape(-1, 128):
        opt.zero_grad()
        logits = net(x[ix]).squeeze(-1)
        prob = (logits.softmax(-1) * outcome[ix]).sum(-1)
        loss = nn.functional.binary_cross_entropy(prob.clamp(1e-6, 1 - 1e-6), truth[ix])
        if not loss.isfinite():
            raise ArithmeticError("Divergent training")
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return net.eval().requires_grad_(False), np.asarray(losses)


def infer(net, packet, with_memory=True):
    return net(inputs(packet, with_memory)).squeeze(-1).double().softmax(-1).numpy()


def variance(prob, targets):
    trial = prob @ TRIAL.T
    joint = (prob * targets) @ TRIAL.T
    cov = joint - trial * (prob * targets).sum(-1, keepdims=True)
    return cov**2 / (trial * (1 - trial)).clip(min=1e-15)


def select(prob, targets):
    utility = variance(prob, targets)
    return (utility >= utility.max(-1, keepdims=True) - 1e-12).argmax(-1)


def posterior(prob, target, index, answer):
    mask = TRIAL[index] == answer[:, None]
    weights = mask * prob
    if (weights.sum(-1) <= 0).any():
        raise ValueError("Impossible inspection")
    return (weights * target).sum(-1) / weights.sum(-1)


def transfers(book, family, values):
    """Decode which option actually changed from paired library receipts."""
    changed = np.arange(2) == values[..., None]
    obs = book[family[:, None, None], np.arange(2), changed.astype(int), 1]
    before = book[family, :, 0, 1][:, None]
    decoded = obs != before
    if not (decoded.sum(-1) == 1).all():
        raise ValueError("Ambiguous change")
    return decoded.argmax(-1)


def report():
    torch.set_num_threads(1)
    a = io.load(data.DEST, PINS[6364])
    obs, _ = world(TEST)
    family = np.repeat(np.arange(6), 256)
    y = transfers(a["book"], family, np.column_stack([obs["recorded"], obs["episode"]]))
    obs["recorded"] = y[:, :4]
    obs["episode"] = y[:, 4]
    targets = evidence(obs)[0]
    params = []
    learned = []
    solo = []
    for seed in SEEDS:
        net, loss = fit(seed)
        params.append(
            {
                "loss": loss,
                **{key: val.numpy() for key, val in net.state_dict().items()},
            }
        )
        learned.append(infer(net, obs))
        solo.append(infer(net, obs, False))
    probs = np.stack([*learned, exact(obs)])
    choice = np.stack([select(p, targets) for p in probs])
    return {
        "run": 6367,
        "registration": data.REG,
        "sources": [PINS[6364]],
        "seeds": SEEDS,
        "test": TEST,
        "layout": "Observation packet, learned distributions for two seeds then exact likelihood, and the chosen single-bit interventions. One row per family, condition and draw. No held target directions or experimental replies. solo omits the episode.",
    }, {
        **obs,
        "family": family,
        "probs": probs,
        "solo": np.stack(solo),
        "choice": choice,
        **{k: np.stack([row[k] for row in params]) for k in params[0]},
    }


if __name__ == "__main__":
    io.save(DEST, *report())
