"""Compute the value of a parser diagnostic for an approved prediction grid."""

from itertools import combinations

import numpy as np
import rtm_staged_relation_prior as memory


def projections(variants, gates):
    evidence, positives, design_weights = [], [], []
    for gate in gates:
        queries = tuple(i for i in range(4) if gate & (1 << i))
        for target in queries:
            for witness in range(4):
                if target == witness:
                    continue
                for result in (0, 1):
                    selected = variants[:, gate] * (memory.CELLS[:, witness] == result)
                    evidence.append(selected.sum(axis=-1))
                    positives.append(selected @ memory.CELLS[:, target])
                    design_weights.append(1 / (len(gates) * len(queries) * 3))
    evidence = np.stack(evidence)
    positives = np.stack(positives)
    design_weights = np.array(design_weights)
    assert np.allclose(design_weights @ evidence, 1., atol=1e-12, rtol=0.)
    return evidence, positives, design_weights


def risk(masses, design):
    evidence, positives, weights = design
    total = evidence @ masses
    yes = positives @ masses
    residual = np.divide(yes * np.maximum(total - yes, 0.), total, out=np.zeros_like(total), where=total > 0.)
    return weights @ residual


def actions(variants, gates, count):
    allowed = tuple((gate, indices) for gate in gates for indices in combinations(range(4), count))
    outcomes = []
    for gate, indices in allowed:
        encoded = (memory.CELLS[:, indices] @ (2 ** np.arange(count))).astype(int)
        outcomes.append(np.stack(tuple(variants[:, gate, encoded == result].sum(axis=-1) for result in range(2**count)), axis=-1))
    probability = np.stack(outcomes, axis=1)
    assert np.allclose(probability.sum(axis=-1), 1., atol=1e-12, rtol=0.)
    return allowed, probability


def information(prior, outcomes):
    average = np.einsum("h,hao->ao", prior, outcomes)
    conditional = (outcomes * np.log2(np.maximum(outcomes, 1e-15))).sum(axis=-1)
    return np.maximum(0., -(average * np.log2(np.maximum(average, 1e-15))).sum(axis=-1) + prior @ conditional)


def risk_gain(prior, outcomes, design):
    joint = prior[:, None, None] * outcomes
    after = risk(joint.reshape(len(prior), -1), design).reshape(outcomes.shape[1:]).sum(axis=-1)
    gain = risk(prior, design) - after
    assert gain.min() >= -1e-12
    return np.maximum(0., gain)


def validate(prior, outcomes, design):
    initial_loss = risk(prior, design)
    gained = risk_gain(prior, outcomes, design)
    maximum = 0.
    for index, expected in enumerate(gained):
        direct = 0.
        for likelihood in outcomes[:, index].T:
            joint = prior * likelihood
            mass = joint.sum()
            if mass:
                direct += mass * risk(joint / mass, design)
        maximum = max(maximum, abs(initial_loss - direct - expected))
    assert maximum < 1e-12
    return maximum
