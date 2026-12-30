"""Revise old responses that identified the support, preserving all competing statistics."""

import json
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_granitepondtern as study0
from rtm_repair_memodaydory_granitepondtern import core, gate, u

SEEDS = range(210101001, 210101005)
EDITS = ("oneold", "earlyold", "manyold", "critical", "negateall")


def winner(C):
    tags = np.sort(C[1:, :22] ** 2, axis=1)[:, -2:].sum(1)
    j = int(tags.argmax()) + 1
    q = C[0] ** 2 + C[j] ** 2
    return j, np.argsort(-q, kind="stable")[:2]


class Ledger:
    def __init__(self, R, M, events):
        X, r, y = events
        self.x = gate.net.design(X).astype(np.int64)
        self.t = np.column_stack([np.ones(len(y)), 1.0 - 2.0 * M[r]]).astype(np.int64)
        gap = u.p.context(R)[1][r] * (32 + 0.01 * R.shape[-1])
        self.g = np.rint(gap).astype(np.int64)
        assert self.g.min() >= 0 and self.g.max() <= 32
        np.testing.assert_allclose(gap, self.g, atol=1.0e-10, rtol=0.0)
        self.y = y.copy()
        self.C = self.sum(slice(None))

    def sum(self, sel):
        return self.t[sel].T @ ((self.g[sel] * self.y[sel])[:, None] * self.x[sel])

    def flip(self, sel):
        D = self.sum(sel)
        before = self.C.copy()
        self.C -= 2 * D
        self.y[sel] *= -1
        np.testing.assert_array_equal(self.C**2 - before**2, -4 * D * (before - D))
        return winner(self.C)

    def critical(self):
        j, _ = winner(self.C)
        ids = np.argsort(-(self.C[j, :22] ** 2), kind="stable")[:2]
        frozen = self.C[j, ids]
        losses = []
        for i in range(0, 768, 64):
            D = self.sum(slice(i, i + 64))[j, ids]
            losses.append(4 * int(D @ (frozen - D)))
        start = 64 * int(np.argmax(losses))
        return slice(start, start + 64)


def new_history(R, M, events, prior):
    return winner(Ledger(R, M, events).C)


def check(a, b):
    assert a[0] == b[0]
    np.testing.assert_array_equal(a[1], b[1])


def review(state, alt, info):
    R, M, events = state["R"], state["M"], state["events"]
    x, r, y = events
    log = Ledger(R, M, events)
    current = state["R1"], state["F1"], state["M1"], state["obs"]
    saved = state["old"]
    check(saved, winner(log.C))
    C = log.C.copy()
    changed = []
    for key, s in zip(
        EDITS,
        (slice(1), slice(64), slice(256), log.critical(), slice(768)),
        strict=True,
    ):
        stats = []
        for step in range(3):
            old = log.flip(s)
            new = y.copy()
            if step != 1:
                new[s] *= -1
            reference = Ledger(R, M, (x, r, new))
            np.testing.assert_array_equal(log.y, new)
            np.testing.assert_array_equal(log.C, reference.C)
            check(old, winner(reference.C))
            z, (ids, c) = gate.decode(*current, old)
            direct, (j, b) = gate.decode(*current, winner(reference.C), True)
            np.testing.assert_array_equal(j, ids)
            np.testing.assert_allclose(b, c, atol=2.0e-12, rtol=0.0)
            np.testing.assert_allclose(direct, z, atol=2.0e-12, rtol=0.0)
            if step == 0:
                first = (old, ids, c, z, log.C.copy())
                alt[key] = z
                alt["external" + key] = direct
                stats = [
                    int(np.count_nonzero(y[s])),
                    int(old[0] != saved[0]),
                    int(set(old[1]) != set(saved[1])),
                    int(len(ids) != len(state["ids"])),
                    int(set(ids) != set(state["ids"])),
                    int(np.count_nonzero(z != state["z"])),
                    len(state["ids"]),
                    len(ids),
                ]
            else:
                ref = (
                    (saved, state["ids"], state["coef"], state["z"], C)
                    if step == 1
                    else first
                )
                check(old, ref[0])
                for actual, expected in zip((ids, c, z, log.C), ref[1:], strict=True):
                    np.testing.assert_array_equal(actual, expected)
                if key == "manyold":
                    alt["restored" if step == 1 else "repeated"] = z
        log.flip(s)
        np.testing.assert_array_equal(log.C, C)
        np.testing.assert_array_equal(log.y, y)
        changed.extend(stats)
    info["edits"] = changed


def agreement(target, groups, pred, kw, record, state):
    record["compare"].extend(EDITS)
    held = record["req"] & record["held"] & groups.astype(bool)
    stats = []
    for key in EDITS:
        np.testing.assert_array_equal(pred[key], pred["external" + key])
        change = pred[key] != pred["protected"]
        stats.extend([int(change.sum()), int((change & held).sum()), int(change.any())])
    for key, other in (
        ("restored", "protected"),
        ("repeated", "manyold"),
        ("negateall", "protected"),
    ):
        np.testing.assert_array_equal(pred[key], pred[other])
    kw["info"]["impact"] = stats


def trial(seed, k, trained, rate, n=256):
    with patch.object(gate, "history", new_history):
        return study0.compare(
            seed, k, trained, rate, n, controls=(), extend=review, after=agreement
        )


def study(seeds):
    return [core.batch(s, trial) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
