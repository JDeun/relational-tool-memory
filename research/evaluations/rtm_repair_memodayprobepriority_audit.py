"""Verify R9613 priority-ordered DP transcripts against regenerated histories."""

from functools import cache

import numpy as np
import rtm_repair_memodayscalelog_data as history
from rtm_repair_memodaytwincache_audit import _choose, _posterior
from rtm_repair_memodaytwincache_data import generate

eq = np.testing.assert_array_equal


def orders(order, priority):
    if (
        priority.shape != (2, 16)
        or priority.dtype.kind not in "iuf"
        or not np.isfinite(priority).all()
    ):
        raise ValueError("Expected two finite context priority vectors")
    # Rank each arm by counting strictly higher priorities, then preserve ties.
    rows = [order]
    for p in priority:
        rank = (p[None, :] > p[:, None]).sum(axis=1)
        index = np.argsort(rank[order % 16], axis=1, kind="stable")
        rows.append(np.take_along_axis(order, index, axis=1))
    return np.stack(rows, axis=1)


def _replay(bank, priority):
    n = len(bank["old"])
    prefix = (n, 2, 2, 4, 3)
    ranked = orders(bank["order"], priority)
    for key, width in (("site", 8), ("copy", 8), ("reply", 8), ("prob", 32)):
        values = bank[key]
        eq(values.shape, (*prefix, width))
        eq(values.dtype, np.float64 if key == "prob" else np.int8)
        eq(values[:, :, :, :2], values[:, :, :, 2:])
    for key, shape in (("ns", (*prefix, 2)), ("build", ()), ("pages", (2,))):
        value = bank[key]
        eq(value.shape, shape)
        if value.dtype.kind not in "iu" or (value <= 0).any():
            raise ValueError("Expected positive timing and page measurements")
    rng = np.random.default_rng(961302)
    eq(bank["schedule"].shape, prefix)
    eq(bank["schedule"].dtype, np.int8)
    eq(
        bank["schedule"].reshape(-1, 3),
        np.stack([rng.permutation(3) for _ in range(n * 16)]),
    )

    # The first eight ranked sites suffice for eight first-eligible DP actions.
    choose = cache(_choose)
    posterior = cache(_posterior)
    expected = np.empty_like(bank["prob"])
    for idx in np.ndindex(prefix):
        h, shared, twin, phase, arm = idx
        order = ranked[h, arm, :8]
        words = [""] * 8
        for step in range(8):
            rank = choose(4, tuple(words))
            site = order[rank]
            copy = len(words[rank])
            if (
                copy > 1
                or site != bank["site"][idx][step]
                or copy != bank["copy"][idx][step]
            ):
                raise AssertionError(("Invalid ranked DP query", idx, step))
            reply = (
                bank["cache"][h, shared, twin, copy, site]
                if phase % 2
                else bank["truth"][h, twin, site]
            )
            if reply != bank["reply"][idx][step]:
                raise AssertionError(("Invalid SQL reply", idx, step))
            words[rank] += "0" if reply == bank["old"][h, site] else "1"
        p = posterior(tuple(words))
        expected[idx].fill(p[-1])
        expected[idx][order] = p[:8]
    eq(bank["prob"], expected)


def audit(bank, priority):
    route = history.read(9329)["route"]
    for key, value in generate(route, 961301).items():
        eq(bank[key].dtype, value.dtype)
        eq(bank[key], value)
    eq(bank["old"].shape, (512, 32))
    sign = (bank["keys"] == bank["route"][:, 1, None]) == bank["actions"]
    eq(bank["old"], np.where(sign.sum((1, 3)) >= 32, 1, -1))
    _replay(bank, priority)
