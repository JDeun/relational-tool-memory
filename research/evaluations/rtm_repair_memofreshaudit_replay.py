"""Exact enumeration of audit histories, source states and binary reports."""

from itertools import product

import numpy as np


def _joint(audit, before, changes):
    """Numerators for a given audit string and a correct or incorrect report."""
    # Common denominator is 2 starting states * 50 transition parts *
    # 10**5 for the four audits and the separate report.
    correct = wrong = 0
    for old, new in product((1, 9), repeat=2):
        weight = changes if old != new else 50 - changes
        for i, success in enumerate(audit):
            rate = old if i < before else new
            weight *= rate if success else 10 - rate
        correct += weight * new
        wrong += weight * (10 - new)
    return correct, wrong


def replay():
    """Return probabilities of skip, effective true reply and effective opposite."""
    mass = np.zeros((2, 6, 3), dtype=np.int64)
    for env, changes in enumerate((1, 25)):
        for policy, before in enumerate((3, 3, 4, 0, 3, 3)):
            for audit in product((False, True), repeat=4):
                correct, wrong = _joint(audit, before, changes)
                # A mistaken transition prior affects the decision only.
                # The branch masses always use the actual transition law.
                assumed = 0 if policy == 1 else changes
                yes, no = _joint(audit, before, assumed)
                p = yes / (yes + no)
                if policy == 5:
                    branch = (correct + wrong, 0, 0)
                elif policy == 4 or p >= 0.7 - 1e-12:
                    branch = (0, correct, wrong)
                elif p <= 0.3 + 1e-12:
                    branch = (0, wrong, correct)
                else:
                    branch = (correct + wrong, 0, 0)
                mass[env, policy] += branch
    return mass / (2 * 50 * 10**5)
