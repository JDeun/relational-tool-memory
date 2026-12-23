"""Exact Hamming bounds for the 64 equiprobable one-switch patterns.

Use ranks in the recovered order. Walk t=1,...,32 first with initial bit
zero, then with bit one, closing the cycle. Each step flips just one site.
Even the step from a constant pattern to t=1 flips only rank zero. Each
site flips twice, exactly 32 steps apart.

The first k probes cut this cycle at their 2k flips. The resulting arcs
have lengths equal to the k circular gaps between probe ranks, repeated
twice. Distinct arcs give distinct transcripts since any shorter path
between two arcs crosses at least one flip and repeats no site. Inside
one arc each site changes at most once, so b simultaneous probes make
at most b+1 pieces. Every interior cut is attainable at an unqueried site.
"""

import numpy as np


def _partition(cost, pieces):
    """Minimum total loss for each length split into at most 'pieces' parts.

    Append the final part to an optimal shorter partition. Zero-length
    parts allow unused cuts, with surplus queries spent on irrelevant sites.
    """
    best = cost.copy()
    for _ in range(1, pieces):
        best = np.array([np.min(best[: n + 1] + cost[n::-1]) for n in range(len(cost))])
    return best


def bounds():
    """Return expected wrong sites per pattern and exact identification limits."""
    sites = 32
    patterns = 2 * sites
    lengths = np.arange(sites + 1, dtype=np.int64)
    # In a final arc of length n, Hamming distance is path distance.
    # Coordinate-wise majority is a median pattern and incurs total loss
    # sum(min(i, n-i) for i=1..n-1) = floor(n^2/4), even allowing arbitrary
    # binary predictions outside the pattern family.
    loss = lengths**2 // 4

    # Four second-wave probes allow five pieces per first-wave arc.
    # Optimize four gaps on the half-cycle, then count both copies. Allowing
    # empty initial gaps relaxes the problem. The witness uses positive gaps.
    after_four = _partition(loss, 5)
    two_cost = 2 * _partition(after_four, 4)[sites]
    first = np.arange(0, sites, 8, dtype=np.int64)
    gaps = np.diff(np.append(first, sites))
    paths = 2 * 4 * 5
    # At most one pattern per transcript can be predicted perfectly.
    # Equal first gaps attain this bound by cuts into sizes 2,2,2,1,1.
    if two_cost != patterns - paths or two_cost != 2 * after_four[gaps].sum():
        raise ValueError("Transcript bound and four-probe construction disagree")

    # Backward induction for 3+3+2. First ranks 0,11,22 give gaps 11,11,10.
    # Four parts of length at most three can each be resolved by two probes.
    after_three = _partition(_partition(loss, 3), 4)
    three_cost = 2 * _partition(after_three, 3)[sites]
    if three_cost or after_three[[11, 11, 10]].sum():
        raise ValueError("Three-wave construction failed to identify every pattern")

    # One bit per serial call requires ceil(log2(64)) calls. Rank zero
    # reveals the initial bit. Five balanced threshold queries then locate t.
    serial = (patterns - 1).bit_length()
    after_one = loss
    for _ in range(serial - 1):
        after_one = _partition(after_one, 2)
    if after_one[sites]:
        raise ValueError("Serial binary search cannot reach the information bound")
    return {
        "two": np.array(two_cost / patterns),
        "three": np.array(three_cost / patterns),
        "paths": np.array(paths, dtype=np.int64),
        "serial": np.array(serial, dtype=np.int64),
        "first": first,
    }
