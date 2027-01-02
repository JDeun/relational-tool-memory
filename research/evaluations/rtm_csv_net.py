"""An event-set encoder shared across targets and helper pairs, trained from scratch."""

from itertools import combinations, product

import numpy as np
import torch
from rtm_csv_circle import INPUTS
from torch import nn

PAIRS = tuple(combinations(range(4), 2))
ADDRESS = torch.tensor(
    [[x[i] * 2 + x[j] for i, j in PAIRS] for x in INPUTS], dtype=torch.long
)


def design(disjoint=True):
    for p, q in product(PAIRS, repeat=2):
        if disjoint and (p in ((0, 1), (2, 3)) or q in ((0, 1), (2, 3))):
            continue
        if p == q or set(p).isdisjoint(q) != disjoint:
            continue
        for a, b in product(range(2), repeat=2):
            yield tuple(
                x + (int(x[p[0]] == x[p[1]]) ^ a, int(x[q[0]] == x[q[1]]) ^ b)
                for x in INPUTS
            )


def statistics(hist):
    rows = np.asarray(hist, dtype=np.int64)
    if rows.shape != (16, 6) or not np.isin(rows, [0, 1]).all():
        raise ValueError("bad records")
    blocks = []
    for target in (4, 5):
        acc = []
        for i, j in PAIRS:
            bits = rows[:, [i, j, target]]
            a, b, c = (2 * bits - 1).T
            low = np.stack((a, b, c, a * b, a * c, b * c)).mean(1)
            freq = np.bincount(bits @ np.array([4, 2, 1]), minlength=8) / 16.0 - 0.125
            acc.append(np.r_[low, freq])
        blocks.append(acc)
    return torch.tensor(np.asarray(blocks), dtype=torch.float64)


def remove(events):
    x = events.clone()
    x[..., 6:] = 0
    return x


class Memory(nn.Module):
    def __init__(self, coupled=True):
        super().__init__()
        self.write = nn.Linear(14, 16, dtype=torch.float64)
        self.read = nn.Linear(16, 4, dtype=torch.float64)

        self.joint_head = (
            nn.Sequential(
                nn.Linear(2, 12, dtype=torch.float64),
                nn.Tanh(),
                nn.Linear(12, 4, dtype=torch.float64),
            )
            if coupled
            else None
        )

    def encode(self, features):
        return torch.tanh(self.write(features))

    def decode(self, slots):
        # B x 2 targets x 6 pairs x 4 possible observations.
        scores = self.read(slots)
        pair_scores = (
            torch.stack([scores[..., a, t] for a, t in enumerate(ADDRESS.T)], -1)
            .sum(-1)
            .transpose(-1, -2)
        )

        return (
            self.joint_head(pair_scores) if self.joint_head is not None else pair_scores
        )

    def forward(self, features):
        return self.decode(self.encode(features))


def train(seed, reduced, steps=160, coupled=True):
    torch.manual_seed(seed)
    data = list(design())
    events = torch.stack([statistics(row) for row in data])
    truth = torch.tensor(data, dtype=torch.float64)[:, :, 4:]
    if reduced:
        events = remove(events)
    model = Memory(coupled)
    opt = torch.optim.Adam(model.parameters(), lr=0.02)
    losses = []
    for i in range(steps):
        logits = model(events)
        if coupled:
            indices = (truth[..., 0] * 2 + truth[..., 1]).long()
            loss = nn.functional.cross_entropy(logits.flatten(0, 1), indices.flatten())
        else:
            loss = nn.functional.binary_cross_entropy_with_logits(logits, truth)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return model.eval().requires_grad_(False), losses


def weights(net):
    return {k: v.detach().tolist() for k, v in net.state_dict().items()}


def joint(logits):
    if logits.shape[-1] == 4:
        return np.round(logits.softmax(-1).detach().numpy(), 10).tolist()
    p = torch.sigmoid(logits)
    a, b = p.unbind(-1)
    return np.round(
        torch.stack(((1 - a) * (1 - b), (1 - a) * b, a * (1 - b), a * b), -1)
        .detach()
        .numpy(),
        10,
    ).tolist()


def direct(hist):
    # All helper assignments are present. Reorder by their observed values.
    observed = {tuple(r[:4]): r[4:] for r in hist}
    return [
        [int(list(observed[x]) == [a, b]) for a, b in product((0, 1), repeat=2)]
        for x in INPUTS
    ]


def external(hist, params):
    # Build the same sufficient statistics by counting complete triples explicitly.
    w, b, v, c = [
        np.asarray(params[k])
        for k in ("write.weight", "write.bias", "read.weight", "read.bias")
    ]
    outcomes = np.array(list(product((0, 1), repeat=3)))
    s, t, u = (2 * outcomes - 1).T
    moments = np.stack([s, t, u, s * t, s * u, t * u])
    branches = []
    for goal in (4, 5):
        scores = np.zeros(16)
        for i, j in PAIRS:
            observed = [(r[i], r[j], r[goal]) for r in hist]
            freq = np.array([observed.count(tuple(row)) / 16 for row in outcomes])
            inp = np.r_[moments @ freq, freq - 1 / 8]
            value = v @ np.tanh(w @ inp + b) + c
            scores += np.array([value[2 * r[i] + r[j]] for r in INPUTS])
        branches.append(scores)
    if "joint_head.0.weight" in params:

        def linear(x, k):
            name = f"joint_head.{k}"
            return x @ np.asarray(params[name + ".weight"]).T + np.asarray(
                params[name + ".bias"]
            )

        z = linear(np.tanh(linear(np.stack(branches, axis=1), 0)), 2)
        scaled = np.exp(z - z.max(1, keepdims=True))
        return np.round(scaled / scaled.sum(1, keepdims=True), 10).tolist()
    x, y = [1 / (1 + np.exp(-v)) for v in branches]
    return np.round(
        np.stack([(1 - x) * (1 - y), (1 - x) * y, x * (1 - y), x * y], axis=1), 10
    ).tolist()
