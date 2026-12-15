"""Learn a schema-invariant prior and condition it on verified relation writes."""

from functools import lru_cache
from itertools import combinations

import numpy as np
import torch
from torch import nn

AXES = tuple(combinations(range(6), 4))
POINTS = np.arange(64)
LOCAL = np.arange(16)
WORDS = np.arange(1 << len(LOCAL), dtype=np.int64)
LOCAL_POWERS = 1 << LOCAL
PROJECTIONS = np.array([sum(((POINTS >> axis) & 1) << index for index, axis in enumerate(axes)) for axes in AXES])
EXPANSIONS = np.array([sum(((LOCAL >> index) & 1) << axis for index, axis in enumerate(axes)) for axes in AXES])
BITS = (WORDS[:, None] & LOCAL_POWERS) != 0
MASK_ORDER = np.array([int(mask).bit_count() for mask in LOCAL])
REGULARIZATION = .02


def moment_features():
    intersection = np.bitwise_and.outer(LOCAL, LOCAL)
    basis = 1 - 2 * (MASK_ORDER[intersection] % 2)
    walsh = (2. * BITS - 1.) @ basis / len(LOCAL)
    nonzero = walsh != 0.
    mask_union = np.bitwise_or.reduce(nonzero * LOCAL, axis=1)
    active = np.eye(5)[MASK_ORDER[mask_union]]
    energy = np.column_stack([np.sum(walsh[:, MASK_ORDER == degree] ** 2, axis=1) for degree in range(5)])
    density = np.column_stack([np.mean(nonzero[:, MASK_ORDER == degree], axis=1) for degree in range(1, 5)])
    return active, np.column_stack((active, energy, density))


def projected_training_mass(truth, weights):
    projections = truth[:, EXPANSIONS].astype(np.int64)
    valid = np.stack([np.all(truth == projections[:, index, positions], axis=-1)
                      for index, positions in enumerate(PROJECTIONS)], axis=1)
    multiplicity = valid.sum(axis=1)
    assert np.all(multiplicity > 0)
    words = projections @ LOCAL_POWERS
    mass = np.bincount(words.ravel(), weights=(valid * (weights / multiplicity)[:, None]).ravel(),
                       minlength=len(WORDS))
    assert np.isclose(mass.sum(), 1., rtol=0., atol=2e-12)
    return mass


class RelationPrior(nn.Module):
    def __init__(self, features):
        super().__init__()
        self.register_buffer("features", torch.as_tensor(features, dtype=torch.float64), persistent=False)
        self.coefficients = nn.Parameter(torch.zeros(features.shape[1], dtype=torch.float64))

    def forward(self):
        return self.features @ self.coefficients


def fit_prior(features, empirical_mass):
    model = RelationPrior(features)
    targets = model.features.T @ torch.as_tensor(empirical_mass, dtype=torch.float64)
    optimizer = torch.optim.LBFGS(model.parameters(), max_iter=80, line_search_fn="strong_wolfe",
                                  tolerance_grad=1e-10, tolerance_change=1e-13)

    def loss():
        optimizer.zero_grad()
        objective = torch.logsumexp(model(), 0) - targets @ model.coefficients
        objective = objective + REGULARIZATION * model.coefficients.square().sum() / 2
        objective.backward()
        return objective

    initial = float(loss().detach())
    optimizer.step(loss)
    error = float(loss().detach())
    assert error < initial
    return {"coefficients": model.coefficients.detach().tolist(), "objectiveBefore": initial, "objectiveAfter": error,
            "gradientMaxAbs": float(model.coefficients.grad.abs().max())}


def probabilities(features, coefficients):
    logits = features @ np.asarray(coefficients, dtype=np.float64)
    weights = np.exp(logits - logits.max())
    return weights / weights.sum()


@lru_cache(maxsize=4096)
def compatible_words(known_mask, ones):
    free = ((1 << len(LOCAL)) - 1) ^ known_mask
    entries = np.array([ones], dtype=np.int64)
    while free:
        bit = free & -free
        entries = np.concatenate((entries, entries | bit))
        free ^= bit
    return entries


class RelationMemory:
    """Rebuild the exact state after a write or a correction of a verified observation."""

    def __init__(self, prior):
        self.prior = prior

        @lru_cache(maxsize=1536)
        def local_mass(known_mask, ones):
            return float(prior[compatible_words(known_mask, ones)].sum())

        self.local_mass = local_mass

    def state(self, observations):
        known = dict(observations)
        if any(known[point] != result for point, result in observations):
            return (None,) * len(AXES)
        states = []
        for projection in PROJECTIONS:
            reduced = {}
            for point, result in known.items():
                local = int(projection[point])
                if local in reduced and reduced[local] != result:
                    states.append(None)
                    break
                reduced[local] = result
            else:
                states.append((sum(1 << local for local in reduced),
                               sum(result << local for local, result in reduced.items())))
        return tuple(states)

    def measure(self, state):
        return sum(self.local_mass(*entry) for entry in state if entry is not None) / len(AXES)

    def read(self, state, queries):
        mass = self.measure(state)
        answer = np.zeros(len(queries))
        if not mass:
            return mass, answer
        for projection, entry in zip(PROJECTIONS, state, strict=True):
            if entry is None:
                continue
            known, ones = entry
            for index, local in enumerate(projection[list(queries)]):
                bit = 1 << int(local)
                if known & bit:
                    answer[index] += self.local_mass(known, ones) if ones & bit else 0.
                else:
                    answer[index] += self.local_mass(known | bit, ones | bit)
        return mass, np.clip(answer / (mass * len(AXES)), 0., 1.)


def cross_tool(memory, source, target, queries, mappings, prior):
    source_mass = memory.measure(memory.state(source))
    independent_mass, independent_values = memory.read(memory.state(target), queries)
    masses = np.zeros(len(prior))
    masses[-1] = prior[-1] * independent_mass
    forecasts = np.zeros((len(prior), len(queries)))
    forecasts[-1] = independent_values
    if source_mass:
        for index, mapping in enumerate(mappings):
            joint = (*source, *((int(mapping[point]), value) for point, value in target))
            mass, mapped = memory.read(memory.state(joint), tuple(int(mapping[point]) for point in queries))
            masses[index] = prior[index] * mass / source_mass
            forecasts[index] = mapped
    if not masses.sum():
        return np.full(len(queries), .5), np.full(len(queries), .5), np.r_[np.zeros(len(mappings)), 1.]
    mixture = masses / masses.sum()
    target_only = independent_values if independent_mass else np.full(len(queries), .5)
    return mixture @ forecasts, target_only, mixture
