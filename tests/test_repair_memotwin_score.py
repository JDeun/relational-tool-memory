"""Check that changing an unobserved answer never changes one-query scoring."""

import unittest

import numpy as np
import rtm_repair_memotwin_policy as h
from rtm_repair_memotwin_score import evaluate
from rtm_repair_memotwintext_score import evaluate as readers


def fixture():
    group = np.arange(128) // 8
    kind = np.arange(128) % 8
    y, bits = h.p.simulate(group, kind)
    tree = h.choices(y)
    state = h.p.states(bits)
    i = np.arange(128)
    truth = h.table()[(kind ^ 1)[:, None], state]
    first = h.table()[kind ^ 1, tree["choice"]]
    ask = tree["follow"][i, first]
    second = h.table()[kind ^ 1, ask]
    keep = state != tree["choice"][:, None]
    reply = {
        "reply": first,
        "second": second,
        "keep": keep,
        "remain": keep & (state != ask[:, None]),
    }
    resolved = h.table()[tree["resolved"][..., None], state[:, None, None, :]].astype(
        bool
    )
    single = resolved[:, :, 0]
    a = {
        "states": state,
        "treeresolved": tree["resolved"],
        "one": single[None],
        "blind": single[None],
        "two": resolved[None],
        "without": single[None, :, 0],
        "general": np.zeros(1),
        "restored": np.ones(1, bool),
    }
    return a, reply, truth, kind, group, tree


class TestBranches(unittest.TestCase):
    def test_ceilings(self):
        a, b, y, kind, group, tree = fixture()
        out = evaluate(a, b, y)
        eq = np.testing.assert_array_equal
        eq(out["counts"], [[32, 64, 64, 128, 128, 128]])
        eq(out["passed"], True)
        scores = {
            **out,
            **b,
            "group": group,
            "target": y,
            "near": tree["near"] == (kind ^ 1),
        }
        options = np.repeat(a["one"][0, ..., None], 13, -1)
        options[..., 2] = a["without"][0, :, None, :]
        test = readers(options, scores, 0)
        eq(test["counts"][0], 64)
        scores["second"] = 1 - scores["second"]
        eq(readers(options, scores, 0)["success"], test["success"])

    def test_leaking_neutral_fails(self):
        a, b, y, *_ = fixture()
        a["blind"] = np.repeat(y[None, :, None, :], 2, axis=2)
        with self.assertRaisesRegex(ValueError, "neutral"):
            evaluate(a, b, y)
