"""Analytic joint-success and perfect-topic bounds for variable memory credit."""

import numpy as np


def _credit(counts):
    counts = np.asarray(counts)
    if (
        counts.ndim != 1
        or not counts.size
        or counts.dtype.kind not in "iu"
        or not ((counts >= 0) & (counts <= 6)).all()
    ):
        raise ValueError(
            "Expected a nonempty vector of integer counts from zero to six"
        )
    return (counts.astype(np.float64) + 1) / 8


def expected(topic, links, choice, counts):
    """Return conditional success for each purchased operation, including relinks."""
    credit = _credit(counts)
    topic, links, choice = map(np.asarray, (topic, links, choice))
    if (
        topic.ndim != 1
        or not topic.size
        or topic.dtype.kind not in "iu"
        or links.shape != (4, 2)
        or choice.shape[-3:] != (topic.size, 4, credit.size)
        or not choice.size
        or any(
            x.dtype.kind not in "iub" or not ((x == 0) | (x == 1)).all()
            for x in (topic, links, choice)
        )
    ):
        raise ValueError(
            "Expected binary topics, links and one choice per topic, link pair and count"
        )

    # Translate each purchase back to its topic-zero direction. The uninspected
    # operation stays unchanged with probability 7/8 if the risky one was
    # inspected and 1/2 otherwise.
    axis = np.logical_xor(choice, topic[:, None, None])
    covered = credit * (axis == links[:, 0, None]) + (1 - credit) * (
        axis == links[:, 1, None]
    )
    return 0.5 + (3 / 8) * covered


def ceiling(counts):
    """Best joint accuracy for known topics, uniform link pairs and count slots."""
    credit = _credit(counts)
    # Two agreeing combinations allow perfect coverage. In both conflicting
    # combinations, use the more reliable source, with either optimal at a tie.
    coverage = (1 + np.maximum(credit, 1 - credit).mean()) / 2
    return float(0.5 + (3 / 8) * coverage)
