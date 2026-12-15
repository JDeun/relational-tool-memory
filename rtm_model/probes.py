"""Bounded intervention planning with explicit competing explanations."""

from dataclasses import dataclass
from typing import NamedTuple

from .memory import Observation, check_descriptor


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

    def conclusion(self, observations):
        survivors = self.survivors(observations)
        if len(survivors) != 1:
            return None
        return survivors[0][0]


def validate_receipt(plan, revision, receipt, *, epoch):
    if (plan.epoch is not epoch or plan.revision != revision or not isinstance(receipt, Observation) or receipt.kind != "intervention"
            or plan.descriptor != receipt.descriptor):
        raise ValueError("The execution receipt must match a probe in the current model session and memory revision.")
