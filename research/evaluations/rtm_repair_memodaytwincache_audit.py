"""Independently replay the eight reads and condition on their full transcript."""

from functools import cache
from math import prod

import numpy as np
from rtm_repair_memodaytwincache_exact import best


def _choose(policy, words):
    """Each word contains the ordered mismatch bits at one rank."""
    spent = sum(map(len, words))
    if policy == 4:
        counts = (
            words.count("0"),
            words.count("1"),
            words.count("00"),
            words.count("01") + words.count("10"),
            words.count("11"),
        )
        return words.index(("", "0", "1")[best(counts)[1]])
    if policy == 0 or spent < (4 if policy == 1 else 6):
        return words.index("")
    if policy == 2:
        return spent - 6
    priority = "0" if policy == 1 else "1"
    return words.index(priority if priority in words else ("1" if policy == 1 else "0"))


def _posterior(words):
    # Append a never-read address to recover the posterior for all other sites.
    # Both worlds have prior 1/2 and the same denominator 32 ** (9 + 8).
    # Compute integer joint masses directly, including all repeat replies.
    numerators = [0] * 9
    denominator = 0
    for change, error in ((1, 12), (12, 1)):
        local = []
        for word in (*words, ""):
            same, flipped = 32 - change, change
            for bit in word:
                same *= error if bit == "1" else 32 - error
                flipped *= error if bit == "0" else 32 - error
            local.append((same, flipped))
        likelihood = prod(a + b for a, b in local)
        denominator += likelihood
        for i, (a, b) in enumerate(local):
            numerators[i] += (likelihood // (a + b)) * b
    return tuple(n / denominator for n in numerators)


def audit(bank, raw):
    """Check actions before revealing each reply, then validate all 32 beliefs."""
    prefix = (512, 2, 2, 4, 5)
    eq = np.testing.assert_array_equal
    for key in ("site", "copy", "reply", "prob"):
        arr = raw[key]
        eq(arr.shape, prefix + ((32,) if key == "prob" else (8,)))
        eq(arr[:, :, :, :2], arr[:, :, :, 2:])
    eq(raw["prob"].dtype, np.float64)
    eq(np.sort(bank["order"]), np.broadcast_to(np.arange(32), (512, 32)))
    eq(bank["cache"][:, :, 0, 0], bank["cache"][:, :, 1, 0])
    eq(bank["cache"][:, 1, :, 0], bank["cache"][:, 1, :, 1])

    # A first-eligible scan can never go beyond the eighth rank in eight reads.
    # Neither the true regime nor the copy dependence enters either function.
    choose = cache(_choose)
    posterior = cache(_posterior)
    expected = np.empty_like(raw["prob"])
    for idx in np.ndindex(prefix):
        h, shared, twin, phase, policy = idx
        order = bank["order"][h, :8]
        words = [""] * 8
        for j in range(8):
            rank = choose(policy, tuple(words))
            site = order[rank]
            copy = len(words[rank])
            if copy > 1 or site != raw["site"][idx][j] or copy != raw["copy"][idx][j]:
                raise AssertionError(("Invalid query", idx, j, site, copy))
            reply = (
                bank["cache"][h, shared, twin, copy, site]
                if phase % 2
                else bank["truth"][h, twin, site]
            )
            if reply != raw["reply"][idx][j] or reply not in (-1, 1):
                raise AssertionError(("Invalid cache reply", idx, j, reply))
            words[rank] += "0" if reply == bank["old"][h, site] else "1"
        probs = posterior(tuple(words))
        expected[idx].fill(probs[-1])
        expected[idx][order] = probs[:8]
    eq(raw["prob"], expected)
