"""Smoke-test the CPU path with fresh in-memory responses and no scores on disk."""

import unittest
from contextlib import redirect_stdout
from io import StringIO

import numpy as np
import rtm_repair_latepair_policy as p
from rtm_repair_latepair_check import check
from rtm_repair_latepair_run import capture
from test_repair_reliant_run import Net, tok


class Pipeline(unittest.TestCase):
    def test_both_computations(self):
        data = p.src.challenge(
            {
                "beta": np.linspace(-0.4, 0.7, 20),
                "general": np.arange(24),
                "example": np.array(["old"]),
                "historyExample": np.array(["older"]),
            }
        )
        route = data["index"][:, :2].copy()
        h = data["historyIndex"]
        variant = h[:, 3]
        run_data = {
            **data,
            "variant": variant,
            "route": route,
            "history": ["H"] * 64,
            "query": ["Q"] * 128,
            "description": np.full((8, 2), "op"),
            "intro": "ab",
            "context": "ab",
            "request": "ab",
            "tail": "ab",
        }
        with redirect_stdout(StringIO()):
            raw = capture(Net(), tok, [1, 2], run_data, "cpu")
        raw.update(
            ordinaryError=np.zeros(24),
            ordinaryFirst=np.arange(24),
            ordinaryLast=np.arange(24),
        )
        labels, _, rows = p.base.readers(
            data["historyExample"], data["example"], route, data["receipt"], h
        )
        signal = p.old.previous.strength(data["gram"], route, rows, data["beta"])
        beta = data["beta"].copy()
        beta[-4:] = 0
        d = p.old.previous.strength(data["gram"], route, rows, beta)[:4]
        choice, bank, checks = p.decide(
            raw, labels, rows, data["order"], variant, route[:, 0], signal, d
        )
        np.testing.assert_array_equal(check(data, raw), bank)
        np.testing.assert_array_equal(choice[50:], bank[0])
        np.testing.assert_array_equal(checks, 0)
