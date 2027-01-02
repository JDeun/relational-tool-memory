import unittest

import numpy as np
import rtm_repair_pairspan_verify as v


class Audit(unittest.TestCase):
    def test_deletions(self):
        rng = np.random.default_rng(7317)
        for reader in range(4):
            g = rng.uniform(size=(8, 2, 252))
            g[..., 0] = 0.8
            passed = np.array([reader & 1, reader >> 1], bool)
            v.compare(v.summarize(g, passed), v.s.summarize(g, passed))

    def test_observations(self):
        data, alpha, est, _ = self.fixture()
        f = v.p.inspect(data, alpha, est)
        v.verify_paths(data, alpha, est, f)
        f["matches"][0, 0, 1, 0] *= -1
        with self.assertRaises(AssertionError):
            v.verify_paths(data, alpha, est, f)

    def test_intervention(self):
        from contextlib import redirect_stdout
        from io import StringIO

        import rtm_repair_pairspan_run as runner
        from test_repair_pairspan_run import Net, tok

        data = self.fixture()[0]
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
            x = runner.capture(Net(), tok, [1, 2], live, "cpu")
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
        x["weights"][0, 0, 0, 0] = 1
        with self.assertRaises(AssertionError):
            v.trace(data, x, bank)
        x["weights"][0, 0, 0, 0] = 0
        x["dot"][9, 0] += 0.001
        with self.assertRaises(ValueError):
            v.trace(data, x, bank)

    def fixture(self):
        # No backbone outputs or scored labels are read in this test.
        data = v.io.load(v.src.DEST, v.PINS[7312])
        alpha = v.io.load(v.p.old.orientation.fit.DEST, v.PINS[7126])["alpha"]
        estimate = v.io.load(v.p.old.cal.DEST, v.PINS[7159])["estimate"]
        return data, alpha, estimate, None
