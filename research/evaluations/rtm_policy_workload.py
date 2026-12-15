"""Research-only workload planning on top of the existing probe contract."""

from math import isfinite

from rtm_model.memory import check_descriptor
from rtm_model.probes import ProbePlan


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


def workload_plan(study, revision, survivors, prior, demand, approved, *, epoch):
    """Rank approved actions for a declared workload using the surviving policy mass."""
    prior = normalized_weights(prior, len(study.hypotheses))
    demand = normalized_weights(demand, len(study.descriptors))
    approved = tuple(approved)
    for descriptor in approved:
        check_descriptor(descriptor)
    allowed = set(approved)
    if allowed.difference(study.descriptors):
        raise ValueError("Workload probes must be declared in this study.")

    weights = {name: p for (name, _), p in zip(study.hypotheses, prior, strict=True)}
    total = sum(weights[name] for name, _ in survivors)
    if not total:
        return None
    policies = [(outcomes, weights[name] / total) for name, outcomes in survivors if weights[name]]
    options = [(round(expected_brier_gain(policies, i, demand), 12), -i)
               for i, descriptor in enumerate(study.descriptors) if descriptor in allowed]
    gain, negated = max(options, default=(0, 0))
    if not gain:
        return None
    return ProbePlan(revision, study.descriptors[-negated], tuple(name for name, _ in survivors), epoch)
