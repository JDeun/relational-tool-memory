"""Write a parser relation state from executed, approval-censored observations."""

from collections import Counter

import numpy as np
import rtm_clean_input_admission as geometry
import torch
from torch import nn

MASKS = np.arange(16)
POINTS = np.arange(4)
CELLS = ((MASKS[:, None] >> POINTS) & 1).astype(np.float64)
REGULARIZATION = .015
EM_UPDATES = 60


def features():
    shape = geometry.lane_features(CELLS)
    separate = np.broadcast_to(shape, (16, 16, shape.shape[1]))
    same_point = CELLS @ CELLS.T / 4
    opposite = CELLS @ CELLS[:, ::-1].T / 4
    adjacent_map = (CELLS[:, (1, 0, 3, 2)] + CELLS[:, (2, 3, 0, 1)]) / 2
    adjacent = CELLS @ adjacent_map.T / 4
    mass = CELLS.mean(axis=1)
    # Align contexts without exchanging the roles of admission and parser.
    cross = (same_point, opposite, adjacent, np.outer(mass, mass),
             same_point * mass[:, None], same_point * (1 - mass[:, None]),
             same_point * (1 - same_point))
    return separate, np.concatenate((separate, np.stack(cross, axis=-1)), axis=-1)


def write(approval, parser_observations):
    known, rejected = 0, 0
    for point, value in parser_observations:
        flag = 1 << point
        if known & flag and bool(rejected & flag) != bool(value):
            raise ValueError("Conflicting verified parser outcomes at one setting.")
        known |= flag
        rejected |= value << point
    return sum(value << point for point, value in enumerate(approval)), known, rejected


def read(prior, state):
    approval, known, rejected = state
    weights = prior[approval] * ((MASKS & known) == rejected)
    total = weights.sum()
    assert total > 0.
    return weights / total


def probability(prior, state, query):
    return float(np.clip(read(prior, state) @ CELLS[:, query], 0., 1.))


def best_inspection(prior, state, query, choices):
    belief = read(prior, state)
    goal = CELLS[:, query]
    before = float(belief @ goal)
    variance = before * (1 - before)
    gains = {}
    for point in choices:
        conditional = 0.
        restored = 0.
        for observed in (0, 1):
            part = belief * (CELLS[:, point] == observed)
            mass = float(part.sum())
            if mass:
                forecast = float(part @ goal / mass)
                conditional += mass * forecast * (1 - forecast)
                restored += mass * forecast
        assert abs(restored - before) < 1e-12
        gains[point] = variance - conditional
    chosen = max(gains, key=lambda point: (round(gains[point], 12), -point))
    return chosen, gains[chosen]


class ConditionalRelationPrior(nn.Module):
    def __init__(self, features, base):
        super().__init__()
        self.register_buffer("geometry", torch.tensor(features, dtype=torch.float64), persistent=False)
        self.register_buffer("offset", None if base is None else torch.tensor(np.log(base), dtype=torch.float64),
                             persistent=False)
        self.coefficients = nn.Parameter(torch.zeros(features.shape[-1], dtype=torch.float64))

    def forward(self):
        logits = self.geometry @ self.coefficients
        return torch.log_softmax(logits if self.offset is None else logits + self.offset, dim=-1)


def fit(features, states, *, base=None):
    model = ConditionalRelationPrior(features, base)
    counts = Counter(states)
    keys, mass = zip(*counts.items(), strict=True)
    approval, known, rejected = zip(*keys, strict=True)
    selectors = (MASKS[None] & np.array(known)[:, None]) == np.array(rejected)[:, None]
    approval = torch.tensor(approval, dtype=torch.long)
    permitted = torch.as_tensor(selectors)
    weights = torch.tensor(mass, dtype=torch.float64)
    weights /= weights.sum()
    optimizer = torch.optim.LBFGS(model.parameters(), max_iter=100, line_search_fn="strong_wolfe",
                                  tolerance_grad=1e-10, tolerance_change=1e-13)

    def objective():
        optimizer.zero_grad()
        possible = model()[approval].masked_fill(~permitted, -torch.inf)
        nll = -weights @ possible.logsumexp(-1)
        loss = nll + REGULARIZATION * model.coefficients.square().sum() / 2
        loss.backward()
        return loss

    before = float(objective().detach())
    optimizer.step(objective)
    after = float(objective().detach())
    assert after < before
    return {"coefficients": model.coefficients.detach().tolist(), "objectiveBefore": before, "objectiveAfter": after,
            "gradientMaxAbs": float(model.coefficients.grad.abs().max())}


def frequency_em(states):
    patterns = Counter(states)
    sets = [(gate, (MASKS & known) == rejected, count) for (gate, known, rejected), count in patterns.items()]
    prior = np.full((16, 16), 1 / 16)
    last_change = 0.
    for _ in range(EM_UPDATES):
        counts = np.full((16, 16), .5)
        for gate, matching, count in sets:
            membership = prior[gate] * matching
            counts[gate] += count * (membership / membership.sum())
        current = counts / counts.sum(axis=-1, keepdims=True)
        last_change = float(np.max(abs(current - prior)))
        prior = current
    return {"probabilities": prior.tolist(), "updates": EM_UPDATES, "lastChange": last_change}


def distribution(feature_map, record, *, base=None):
    logits = feature_map @ np.array(record["coefficients"])
    if base is not None:
        logits += np.log(base)
    values = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return values / values.sum(axis=-1, keepdims=True)
