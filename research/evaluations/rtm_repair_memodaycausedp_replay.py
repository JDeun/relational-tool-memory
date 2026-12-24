"""Audit both R9640 eight-read policies before reconstructing source and cause."""

from functools import cache

import numpy as np
import rtm_repair_memodayscalelog_data as history
from rtm_repair_memodaycausewrite_replay import infer
from rtm_repair_memodayresolve_verify import reconstruct
from rtm_repair_memodaytwincache_audit import _posterior
from rtm_repair_memodaytwincache_data import generate

eq = np.testing.assert_array_equal


def _table(plan):
    states = plan["states"]
    actions = plan["standard"], plan["actions"]
    if (
        states.ndim != 2
        or states.shape[1] != 5
        or states.dtype.kind not in "iu"
        or not len(states)
        or any(a.shape != (len(states),) or a.dtype.kind not in "iu" for a in actions)
    ):
        raise ValueError("Expected two action columns over five evidence counts")
    table = {}
    for row, a, b in zip(states.tolist(), *(v.tolist() for v in actions), strict=True):
        state = tuple(row)
        spent = sum(row) + sum(row[2:])
        if min(row) < 0 or spent > 8 or state in table:
            raise ValueError("Invalid or duplicate evidence state")
        if spent < 8 and any(
            action not in (0, 1, 2) or (action and not row[action - 1])
            for action in (a, b)
        ):
            raise ValueError("Action cannot be executed in this state")
        table[state] = a, b
    return table


def _replay(bank, plan):
    n = len(bank["old"])
    prefix = (n, 2, 2, 4, 2)
    table = _table(plan)
    for key in ("site", "copy", "reply", "prob"):
        value = bank[key]
        eq(value.shape, (*prefix, 32 if key == "prob" else 8))
        eq(value.dtype, np.float64 if key == "prob" else np.int8)
        eq(value[:, :, :, :2], value[:, :, :, 2:])
    for key, shape in (("ns", (*prefix, 2)), ("build", ()), ("pages", (2,))):
        value = bank[key]
        if value.shape != shape or value.dtype.kind not in "iu" or (value <= 0).any():
            raise ValueError("Invalid SQLite timings or storage")
    rng = np.random.default_rng(964002)
    eq(bank["schedule"].dtype, np.int8)
    eq(
        bank["schedule"],
        np.stack([rng.permutation(2) for _ in range(n * 16)]).reshape(prefix),
    )
    eq(np.sort(bank["order"]), np.broadcast_to(np.arange(32), (n, 32)))
    eq(bank["cache"][:, :, 0, 0], bank["cache"][:, :, 1, 0])
    eq(bank["cache"][:, 1, :, 0], bank["cache"][:, 1, :, 1])

    @cache
    def rank(policy, words):
        counts = (
            words.count("0"),
            words.count("1"),
            words.count("00"),
            words.count("01") + words.count("10"),
            words.count("11"),
        )
        if counts not in table:
            raise ValueError("Missing evidence state")
        action = table[counts][policy]
        return words.index(("", "0", "1")[action])

    posterior = cache(_posterior)
    expected = np.empty_like(bank["prob"])
    for idx in np.ndindex(prefix):
        h, shared, twin, phase, policy = idx
        # Under first-eligible selection only the first eight sites can be visited.
        order = bank["order"][h, :8]
        words = [""] * 8
        for step in range(8):
            pos = rank(policy, tuple(words))
            site = order[pos]
            copy = len(words[pos])
            if site != bank["site"][idx][step] or copy != bank["copy"][idx][step]:
                raise AssertionError(("Unexpected DP query", idx, step))
            reply = (
                bank["cache"][h, shared, twin, copy, site]
                if phase % 2
                else bank["truth"][h, twin, site]
            )
            if reply != bank["reply"][idx][step]:
                raise AssertionError(("Unexpected SQL reply", idx, step))
            words[pos] += "0" if reply == bank["old"][h, site] else "1"
        p = posterior(tuple(words))
        expected[idx].fill(p[-1])
        expected[idx][order] = p[:8]
    eq(bank["prob"], expected)
    results = []
    for policy in range(2):
        data = [bank[k][..., policy, :] for k in ("prob", "site", "copy", "reply")]
        choices, groups = reconstruct(bank["old"], *data)
        ticks, prior = (choices[[0, 2]] // 4).astype(np.uint8)
        cause = infer(groups)
        for values in (groups, ticks, cause, prior):
            eq(values[..., :2, :], values[..., 2:, :])
        results.append((ticks, cause, prior))
    return tuple(np.stack(pair) for pair in zip(*results, strict=True))


def replay(bank, plan):
    """Rebuild the synthetic worlds and verify each policy in original site order."""
    route = history.read(9329)["route"]
    for key, value in generate(route, 964001).items():
        eq(bank[key].dtype, value.dtype)
        eq(bank[key], value)
    eq(bank["old"].shape, (512, 32))
    same = (bank["keys"] == route[:, 1, None]) == bank["actions"]
    eq(bank["old"], np.where(same.sum((1, 3)) >= 32, 1, -1))
    return _replay(bank, plan)
