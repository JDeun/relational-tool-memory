import unittest

import numpy as np
import rtm_repair_ruleprobe_verify as v


class Audit(unittest.TestCase):
    def test_deletions(self):
        rng = np.random.default_rng(7344)
        idx = np.array(list(np.ndindex(8, 2, 8)))
        idx[:, 2] %= 2
        idx = rng.permutation(idx)
        for reader in range(4):
            raw = rng.integers(-1, 2, (2, 4, 2, 128, 251), dtype=np.int8)
            passed = np.array([reader & 1, reader >> 1], bool)
            saved = v.reduce_votes(idx, raw, passed)
            v.compare(saved, v.s.integrate(idx, {"raw": raw, "passed": passed}))

    def test_intervention(self):
        from contextlib import redirect_stdout
        from io import StringIO

        import rtm_repair_ruleprobe_run as runner
        from test_repair_ruleprobe_run import Net, tok

        data = v.io.load(v.src.DEST, v.PINS[7339])
        live = {
            k: data[k]
            for k in (
                "gram",
                "cross",
                "order",
                "receipt",
                "history",
                "query",
                "intro",
                "description",
                "context",
                "request",
                "tail",
                "beta",
            )
        }
        live.update(
            route=data["index"][:, :2].copy(), variant=data["historyIndex"][:, 3].copy()
        )
        with redirect_stdout(StringIO()):
            x = runner.capture(
                Net(),
                tok,
                [1, 2],
                live,
                "cpu",
                mass=data["mass"],
                reindex=data["reindex"],
            )
        for key in ("ordinaryFirst", "ordinaryLast", "ordinaryError"):
            x[key] = np.zeros(24)
        for key in (
            "liveError",
            "liveFirst",
            "liveLast",
            "staleTop",
            "staleError",
            "staleKL",
        ):
            x[key] = np.zeros(24)
        x["liveTokens"] = np.ones(24)
        bank = v.p.bank(data, x)
        err, checks = v.trace(data, x, bank)
        self.assertLess(max(err), 1e-5)
        self.assertFalse(checks.any())
        x["answerRepeat"][0, 0, 0, 0] = 1
        with self.assertRaises(ValueError):
            v.trace(data, x, bank)
        x["answerRepeat"][0, 0, 0, 0] = 0
        x["dot"][9, 0] += 0.001
        with self.assertRaises(ValueError):
            v.trace(data, x, bank)
