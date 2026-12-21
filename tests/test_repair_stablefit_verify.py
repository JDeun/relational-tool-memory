import unittest

import numpy as np
import rtm_repair_stablefit_verify as v


class Checks(unittest.TestCase):
    def test_independent_clean(self):
        rng = np.random.default_rng(7308)
        idx = np.array(list(np.ndindex(8, 2, 8)))
        idx[:, 2] %= 2
        scores = rng.integers(-1, 2, (2, 6, 4, 128, 2))
        part = rng.integers(-1, 2, (2, 128, 2))
        stable = rng.random((2, 4, 128, 2)) > 0.5
        x = v.s.clean(
            idx, {"stable": stable, "scores": scores, "ordinaryProjection": part}
        )
        for j in range(2):
            np.testing.assert_array_equal(
                x[j], v.clean(idx, scores[j, 0, 0], part[j], stable[j, 0])
            )

    def test_omissions(self):
        rng = np.random.default_rng(7310)
        g = rng.random((8, 2, 498))
        b = np.ones(2)
        flag = np.array([False, True])
        v.compare(v.summarize(g, b, flag), v.s.summarize(g, b, flag))

    def test_frozen_route_end_to_end(self):
        from contextlib import redirect_stdout
        from io import StringIO

        import rtm_repair_grounded_verify as audit
        from rtm_repair_grounded_run import capture
        from test_repair_grounded_verify import Audit
        from test_repair_reliant_run import Net, tok

        data, alpha, est, _ = Audit().fixture()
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
        rng = np.random.default_rng(7308)
        with redirect_stdout(StringIO()):
            raw = capture(Net(), tok, [1, 2], live, "cpu", reader=rng.normal(size=6))
        f = v.p.prior.inspect(data, alpha, est)
        audit.verify_paths(data, alpha, est, f)
        bank = v.p.prior.bank(data, raw)
        y = v.p.evaluate(data, raw, f, rng.normal(size=(5, 6)))
        v.verify(data, raw, f["state"], y["actions"], y["small"], y["votes"])
        table = {k: np.stack([a, a]) for k, a in y.items()}
        table.update(**f, old=np.stack([bank, bank]), passed=np.ones(2, bool))
        mass = rng.dirichlet(np.ones(17), size=(5, 5))
        # Synthetic outcomes so no real predictions or performance are consumed.
        key = data["index"].copy()
        key[:, 2] = rng.integers(2, size=128)
        result = v.s.integrate(key, table, mass, [raw["logits"]] * 2)
        cap = v.upper(raw, key)
        counts = v.reduce_votes(key, table, mass, np.stack((cap, cap)))
        for k, val in counts.items():
            np.testing.assert_allclose(val, result[k], atol=1e-12)
        np.testing.assert_allclose(
            result["freq"][:, :2].sum(1),
            audit.s.integrate(
                key, {**f, "raw": table["old"], "passed": table["passed"]}, mass
            )["use"][1],
        )
        self.assertTrue(
            (result["oracle"] >= result["group"][..., 0].mean(0) - 1e-12).all()
        )
