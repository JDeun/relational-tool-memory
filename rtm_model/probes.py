"""Bounded intervention planning with explicit competing explanations."""

from dataclasses import dataclass
from math import isfinite
from typing import NamedTuple

from .memory import Observation, check_descriptor


def expected_brier_gain(policies, action, demand):
    """Return the expected weighted decrease in probability error from one binary result."""
    probability = sum(weight * outcomes[action] for outcomes, weight in policies)
    if probability <= 0 or probability >= 1:
        return 0
    variance = probability * (1 - probability)
    gain = 0
    for query, importance in enumerate(demand):
        if importance:
            marginal = sum(weight * outcomes[query] for outcomes, weight in policies)
            same = sum(weight * outcomes[query] * outcomes[action] for outcomes, weight in policies)
            gain += importance * (same - probability * marginal) ** 2 / variance
    return gain


def normalized_weights(values, count):
    values = tuple(values)
    if len(values) != count or not all(type(value) in (int, float) and value >= 0 for value in values):
        raise ValueError("Expected one finite nonnegative weight per entry.")
    maximum = max(values, default=0)
    if not maximum or maximum == float("inf"):
        raise ValueError("Expected finite weights with positive total mass.")
    scaled = tuple(value / maximum for value in values)
    total = sum(scaled)
    if not isfinite(total):
        raise ValueError("Expected finite weights with positive total mass.")
    return tuple(value / total for value in scaled)


class ProbePlan(NamedTuple):
    revision: int
    descriptor: tuple[int, ...]
    hypotheses: tuple[str, ...]
    epoch: object


@dataclass(frozen=True)
class ProbeStudy:
    """Each candidate predicts a binary outcome for each permissible input."""

    descriptors: tuple[tuple[int, ...], ...]
    hypotheses: tuple[tuple[str, tuple[int, ...]], ...]

    def __post_init__(self):
        if not self.descriptors or len(set(self.descriptors)) != len(self.descriptors):
            raise ValueError("Expected distinct permitted probes.")
        for descriptor in self.descriptors:
            check_descriptor(descriptor)
        names = [name for name, _ in self.hypotheses]
        if len(names) < 2 or not all(names) or len(set(names)) != len(names):
            raise ValueError("Expected at least two named hypotheses.")
        for _, outcomes in self.hypotheses:
            if len(outcomes) != len(self.descriptors) or any(type(bit) is not int or bit not in (0, 1) for bit in outcomes):
                raise ValueError("Expected one binary outcome per permitted probe.")

    def survivors(self, observations):
        columns = {query: i for i, query in enumerate(self.descriptors)}
        evidence = [(columns[obs.descriptor], obs.rejected) for obs in observations
                    if obs.kind == "intervention" and obs.descriptor in columns]
        return [(name, outcomes) for name, outcomes in self.hypotheses
                if all(outcomes[index] == outcome for index, outcome in evidence)]

    def plan(self, revision, survivors, forecasts, *, epoch):
        if len(forecasts) != len(self.descriptors):
            raise ValueError("Expected one forecast per permitted probe.")
        options = []
        for index, (descriptor, probability) in enumerate(zip(self.descriptors, forecasts, strict=True)):
            zeros = sum(outcomes[index] == 0 for _, outcomes in survivors)
            ones = len(survivors) - zeros
            if zeros and ones:
                uncertainty = abs(0.5 - probability) if probability is not None else 0.0
                options.append((max(ones, zeros), uncertainty, index, descriptor))
        if not options:
            return None
        return ProbePlan(revision, min(options)[-1], tuple(name for name, _ in survivors), epoch)

    def plan_workload(self, revision, survivors, prior, demand, approved, *, epoch):
        """Rank approved actions for a declared workload using the surviving policy mass."""
        prior = normalized_weights(prior, len(self.hypotheses))
        demand = normalized_weights(demand, len(self.descriptors))
        approved = tuple(approved)
        for descriptor in approved:
            check_descriptor(descriptor)
        allowed = set(approved)
        if allowed.difference(self.descriptors):
            raise ValueError("Workload probes must be declared in this study.")

        weights = {name: p for (name, _), p in zip(self.hypotheses, prior, strict=True)}
        total = sum(weights[name] for name, _ in survivors)
        if not total:
            return None
        policies = [(outcomes, weights[name] / total) for name, outcomes in survivors if weights[name]]
        options = [(round(expected_brier_gain(policies, i, demand), 12), -i)
                   for i, descriptor in enumerate(self.descriptors) if descriptor in allowed]
        gain, negated = max(options, default=(0, 0))
        if not gain:
            return None
        return ProbePlan(revision, self.descriptors[-negated], tuple(name for name, _ in survivors), epoch)

    def conclusion(self, observations):
        survivors = self.survivors(observations)
        if len(survivors) != 1:
            return None
        return survivors[0][0]


def validate_receipt(plan, revision, receipt, *, epoch):
    if (plan.epoch is not epoch or plan.revision != revision or not isinstance(receipt, Observation) or receipt.kind != "intervention"
            or plan.descriptor != receipt.descriptor):
        raise ValueError("The execution receipt must match a probe in the current model session and memory revision.")
