"""Synthetic checks of R6781, with all archive access replaced."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_allswap_score as swap
import rtm_repair_cautious_verify as audit
import rtm_repair_gatehold_policy as gate
import rtm_repair_gatehold_score as grade


def sample():
    rng = np.random.default_rng(678100)
    perm = rng.permutation(136)
    train = perm[:80]
    ix = perm[80:112].reshape(2, 8, 2)
    oi = perm[112:]
    locale = np.empty(136, int)
    locale[perm] = np.r_[
        np.repeat([0, 1], 40), np.repeat([0, 1], 16), np.repeat([0, 1], 12)
    ]
    lang = np.arange(48) % 2
    row = np.array([ix[lang[i], j, k] for j, k, i in np.ndindex(8, 2, 48)])
    question = np.array([f"synthetic {i}" for i in range(136)])
    a = {
        "question": question,
        "locale": locale,
        "trainIndex": train,
        "trainY": np.tile([1, -1], 40),
        "heldIndex": ix,
        "ordinaryIndex": oi,
        "language": lang,
        "family": np.arange(48) % 6,
        "row": row,
        "prefix": np.array([f"body {i}\n{question[j]}\n" for i, j in enumerate(row)]),
    }
    oof = rng.uniform(-1, 0, size=(2, 2, 80))
    oof[..., 0] = 8
    oof[0, 0, 79] = 0.4
    oof[:, 1] = oof[0, 1]
    oof[:, 1, 1] = 0.7
    threshold = np.array([[0.4, 0.7], [0, 0.7]])
    scores = rng.normal(size=(2, 3, 136))
    scores[:, 1] = scores[0, 1] - 0.7
    scores[:, 2, ix[0, 0, 0]] = threshold[:, 0]
    scores[:, 0] = scores[:, 2] - threshold[:, 0, None]
    task = rng.normal(size=(2, 768))
    task[:, 0] = 1
    general = rng.normal(size=(2, 24))
    active = np.stack(
        [gate.switch(s, t, row) for s, t in zip(scores, task, strict=True)]
    )
    ordinary = np.stack(
        [gate.switch(s, t, oi) for s, t in zip(scores, general, strict=True)]
    )
    p = {
        "oof": oof,
        "scores": scores,
        "threshold": threshold,
        "task": task,
        "prior48": rng.normal(size=(2, 136)),
        "active": active.reshape(2, 5, 8, 2, 48),
        "ordinary": ordinary,
    }
    return a, p, general


class TestCautiousVerify(unittest.TestCase):
    def test_gates(self):
        a, p, general = sample()
        active, ordinary, stats = audit.gates(a, p, general)
        np.testing.assert_array_equal(active, p["active"])
        np.testing.assert_array_equal(ordinary, p["ordinary"])
        self.assertFalse(active[:, 0, 0, 0, 0].any())
        self.assertTrue(active[0, 2, 0, 0, 0])
        self.assertTrue(stats["miss"][:, 0, 0, 0, 0].all())
        self.assertTrue((stats["correct"] + stats["miss"].sum(-2) == 8).all())
        p["oof"][1, 0, 11] = 0.125
        with self.assertRaises(AssertionError):
            audit.gates(a, p, general)

    def test_wrong_instruction_or_score(self):
        a, p, general = sample()
        a["row"][:2] = a["row"][:2][::-1]
        with self.assertRaises(AssertionError):
            audit.gates(a, p, general)
        a["row"][:2] = a["row"][:2][::-1]
        p["scores"][0, 0, a["ordinaryIndex"][0]] += 0.1
        with self.assertRaises(AssertionError):
            audit.gates(a, p, general)

    def test_all_scores_and_swaps(self):
        a, p, general = sample()
        active, ordinary = p["active"], p["ordinary"]
        rng = np.random.default_rng(678101)
        sign = rng.integers(-1, 2, size=(2, *audit.held.SIGN), dtype=np.int8)
        for h in (0, 6):
            sign[:, :, h] = sign[:, :, h, ..., :1]
        edge = rng.uniform(-1, 1, (48, 4, 2, 16))
        priority = rng.choice([-1, 1], 48)
        first = rng.choice([-1, 1], 48)
        literal = np.tile(first, (18, 1))
        literal[14:16] = priority
        truth = np.stack([priority] * 4 + [first] * 4)
        metric = np.stack(
            [
                grade.metrics(s, h, edge, truth, priority)
                for s, h in zip(sign, active, strict=True)
            ]
        )
        table = np.stack(
            [swap.table(s, h, edge) for s, h in zip(sign, active, strict=True)]
        )
        ix, oi = a["heldIndex"], a["ordinaryIndex"]
        correct = (p["scores"][:, :, ix] > 0) == [True, False]
        results = {
            "metric": metric,
            "fresh": metric.mean((4, 7)),
            "table": table,
            "correct": correct.sum(-2),
            "miss": ~correct,
            "correct48": ((p["prior48"][:, ix] > 0) == [True, False]).sum(-2),
            "ordinaryRaw": (p["scores"][:, :, oi] > 0).sum(-1),
            "ordinary": ordinary.sum(-1),
            "enabled": active.mean((2, 4)),
        }
        bodies = {
            "question": a["question"][np.r_[a["trainIndex"][:72], oi]],
            "language": a["language"],
            "family": a["family"],
        }
        records = {
            6672: bodies,
            6773: a,
            6776: p,
            6779: {"active": active, "ordinary": ordinary, "sign": sign},
            6780: results,
        }
        for j in range(2):
            records[6675 + j] = {"task": np.r_[np.zeros(1728), general[j]]}
            records[6777 + j] = {"margin": sign[j].astype(float)}
        with (
            patch.object(audit.io, "load", side_effect=lambda path, key: records[key]),
            patch.object(
                audit.held.previous, "targets", return_value=(edge, literal, priority)
            ),
            patch.object(audit, "PINS", {i: i for i in range(6596, 6781)}),
        ):
            meta, audit_results = audit.report()
            self.assertEqual(meta["run"], 6781)
            for k in ("metricError", "freshError", "tableError", "ownError"):
                self.assertLess(audit_results[k].max(), 1e-12)
            table[0, 1, 1, 1, 2, 1, 1, 5, 4, 2] += 0.02
            with self.assertRaises(AssertionError):
                audit.report()
