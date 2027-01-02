"""Shared public protocol. No world state, generator parameters, or targets."""

from dataclasses import dataclass

import numpy as np

STAGES = ("ordinary", "split", "copy", "drift")
MODES = ("recurrent", "direct", "flat", "erase", "rewire", "uniform", "blend", "vote")
COST = 0.08
STEPS = 480
TRAIN = 6144
TEST = 1024


def seed(rep, domain):
    assert rep in (1, 2) and domain in range(8)
    return 498101001 + (rep - 1) * 10000 + domain * 100


@dataclass(frozen=True)
class Evidence:
    tags: np.ndarray
    reports: np.ndarray
    audit: np.ndarray

    def select(self, ix):
        return Evidence(*(x[ix].copy() for x in (self.tags, self.reports, self.audit)))

    def __len__(self):
        return len(self.tags)
