"""Measure what contrast pooling erases at an identical native evidence budget."""

from collections import defaultdict
from itertools import combinations
import json
from random import Random

import numpy as np

from rtm_six_field_acquisition import INITIAL, PROBES, QUESTIONS, TRUTH, WEIGHTS, distribution

RUN, SEED, LAYOUTS = 572, 57201, 40


def features(support, outcomes, query):
    distances = [(point ^ query).bit_count() for point in support]
    singles = tuple(sorted(zip(distances, outcomes, strict=True)))
    slots = defaultdict(list)
    for left, right in combinations(range(len(support)), 2):
        field = support[left] ^ support[right]
        if field.bit_count() != 1:
            continue
        nearer, farther = (left, right) if distances[left] < distances[right] else (right, left)
        slots[field].append((distances[nearer], distances[farther], outcomes[nearer], outcomes[farther]))
    pooled = tuple(sorted(edge for items in slots.values() for edge in items))
    addressed = tuple(sorted(tuple(sorted(items)) for items in slots.values()))
    return (singles, pooled), (singles, addressed)


class Bucket:
    def __init__(self):
        self.mass = self.first = self.second = 0.
        self.low = self.high = None
        self.observations = 0

    def observe(self, probability, mass, scenario):
        self.mass += mass
        self.first += mass * probability
        self.second += mass * probability * probability
        self.observations += 1
        if self.low is None or probability < self.low["probability"]:
            self.low = dict(scenario, probability=probability)
        if self.high is None or probability > self.high["probability"]:
            self.high = dict(scenario, probability=probability)

    def variance_loss(self):
        return max(0., self.second - self.first**2 / self.mass)


def report(groups):
    mass = sum(bucket.mass for bucket in groups.values())
    witnessed = [bucket for bucket in groups.values() if bucket.high["probability"] - bucket.low["probability"] > 1e-10]
    exemplar = max(witnessed, key=lambda bucket: bucket.high["probability"] - bucket.low["probability"], default=None)
    return {"representations": len(groups), "aliasedRepresentations": len(witnessed), "enumeratedMass": mass,
            "massWithDifferentProbabilities": sum(bucket.mass for bucket in witnessed) / mass,
            "unavoidableBrierGap": sum(bucket.variance_loss() for bucket in groups.values()) / mass,
            "largestPairDifference": exemplar.high["probability"] - exemplar.low["probability"] if exemplar else 0.,
            "concreteAlias": {"left": exemplar.low, "right": exemplar.high, "classSize": exemplar.observations}
            if exemplar else None}


def analyse(layouts, weights):
    pools, fields = defaultdict(Bucket), defaultdict(Bucket)
    for support, queries in layouts:
        outcome_rows, assignment = np.unique(TRUTH[:, support], axis=0, return_inverse=True)
        for label, vector in enumerate(outcome_rows):
            filters = assignment == label
            partial = weights[filters]
            mass = float(partial.sum())
            if mass == 0:
                continue
            probabilities = partial @ TRUTH[filters][:, queries] / mass
            observed = tuple(int(y) for y in vector)
            for query, probability in zip(queries, probabilities, strict=True):
                first, second = features(support, observed, query)
                example = {"support": support, "observed": observed, "query": query}
                pools[first].observe(float(probability), mass, example)
                fields[second].observe(float(probability), mass, example)
    pooled, addressed = report(pools), report(fields)
    assert abs(pooled["enumeratedMass"] - 10 * LAYOUTS) < 1e-8
    assert abs(pooled["enumeratedMass"] - addressed["enumeratedMass"]) < 1e-8
    assert addressed["unavoidableBrierGap"] <= pooled["unavoidableBrierGap"] + 1e-10
    return {"pooled": pooled, "fieldAddressed": addressed,
            "lowerBoundRecovered": pooled["unavoidableBrierGap"] - addressed["unavoidableBrierGap"]}


def trial_layouts():
    rng = Random(SEED)
    return [(INITIAL + tuple(rng.sample(PROBES, 3)), tuple(rng.sample(QUESTIONS, 10))) for _ in range(LAYOUTS)]


def main():
    layouts = trial_layouts()
    rows = {name: analyse(layouts, distribution(weights)) for name, weights in
            zip(("familiar", "compositionShift"), WEIGHTS, strict=True)}
    print(json.dumps({"run": RUN, "seed": SEED, "layouts": LAYOUTS, "panels": rows}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
