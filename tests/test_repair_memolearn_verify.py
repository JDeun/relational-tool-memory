"""R7452 verification on fabricated executions and paired decisions."""

import unittest

import numpy as np
import rtm_repair_memolearn_policy as p
import rtm_repair_memolearn_score as s
import rtm_repair_memolearn_verify as audit


def _fixture():
    runs = []
    for i in range(32):
        triplet = []
        for j in range(3):
            a = 10 * (i + 1) + j
            b = 3000 + a
            triplet.append((repr((a, b)), repr(a), repr(b)))
        runs.append(triplet)
    d = {"runs": np.asarray(runs), "rows": np.array(list(np.ndindex(32, 2, 2)))}
    phi = audit.src.encode(d["runs"])
    d["testPhi"] = phi
    # Evaluate the two option similarities separately, then take the difference.
    memory = phi[:, :2].mean(axis=1)
    gap = (memory * phi[:, 2, :1]).sum(-1) - (memory * phi[:, 2, 1:]).sum(-1)
    rng = np.random.default_rng(7452)
    raw = []
    for m in range(2):
        x = rng.integers(-5, 6, size=(13, 2, 128, 2)).astype(float)
        x[0, 1] = x[0, 0]
        x[2] = gap.T.repeat(4, axis=1)[..., None] * [0.5, -0.5]
        x[2, :, 1::2] *= -1
        x[6, 0, :2] = [[1e-12, 0], [0, 0]]
        x[6, 1, :2] = [[-2e-12, 0], [0, 0]]
        x[5, 0, :2] = [[0, 3], [2, 3]]
        x[11] = x[5]
        x[11, 0, 0, 0] = 1e-5
        live = x[5].copy()
        live[0, 0, 0] = 0.003
        first = np.arange(24)
        last = first.copy()
        last[-1] += m
        raw.append(
            {
                "logits": x,
                "live": live,
                "curve": np.ones((3, 80)),
                "norm": np.ones((2, 128)),
                "replayError": np.full(512, 0.003),
                "ordinaryError": np.full(24, 1e-5),
                "ordinaryFirst": first,
                "ordinaryLast": last,
            }
        )
    return d, raw


def _perfect():
    v = np.zeros((2, 32, 2, 2, 13), dtype=np.int8)
    v[..., 5] = [1, -1]
    return {"votes": v, "passed": np.ones(2, dtype=bool)}


class MemoLearnVerify(unittest.TestCase):
    def test_raw_order_and_checks(self):
        d, raw = _fixture()
        z = audit.decisions(d, raw)
        np.testing.assert_array_equal(z["passed"], [True, False])
        np.testing.assert_array_equal(z["control"], np.arange(5))
        np.testing.assert_array_equal(z["threshold"], [0.05, 0.01, 0.01, 0.01, 0.01])
        np.testing.assert_array_equal(z["votes"][0, 0, 0, :, 6], [0, -1])
        for m, i, language, w in np.ndindex(2, 32, 2, 2):
            row = 4 * i + 2 * language
            x = raw[m]["logits"][:, w, row : row + 2]
            diagonal = x[:, 0, 0] + x[:, 1, 1]
            other = x[:, 0, 1] + x[:, 1, 0]
            np.testing.assert_allclose(
                z["margin"][m, i, language, w], diagonal - other, rtol=0, atol=1e-12
            )
        np.testing.assert_array_equal(z["votes"][..., 0, 0], z["votes"][..., 1, 0])

    def test_independent_agreement(self):
        d, raw = _fixture()
        frozen = p.freeze(d, raw)
        rebuilt = audit.decisions(d, raw)
        audit._check(frozen, rebuilt)
        audit._check(s.evaluate(frozen), audit.rebuild(rebuilt))

    def test_invalid_controls(self):
        d, raw = _fixture()
        for method in (0, 2):
            x = raw[1]["logits"].copy()
            x[method, 1, 117, 1] += 0.01
            with self.subTest(method=method), self.assertRaises(AssertionError):
                audit.decisions(d, [raw[0], dict(raw[1], logits=x)])
        raw[0]["replayError"][2] = np.nan
        with self.assertRaises(ValueError):
            audit.decisions(d, raw)

    def test_rounding_cannot_change_a_fixed_vote(self):
        d, raw = _fixture()
        d["runs"][0, 2] = ("('a',)", "'x'", "'y'")
        for r in raw:
            r["logits"][2, :, :4] = 0
        raw[0]["logits"][2, 0, 0] = [9e-13, -9e-13]
        with self.assertRaises(AssertionError):
            audit.decisions(d, raw)

    def test_language_and_physical_vetoes(self):
        z = _perfect()
        z["votes"][:, :, 1, :, 4] = [1, -1]
        z["passed"][1] = False
        y = audit.rebuild(z)
        np.testing.assert_array_equal(y["score"][..., 4], 6)
        np.testing.assert_array_equal(y["score"][..., 5], 8)
        np.testing.assert_array_equal(y["lang"][0, :, 4], [0.5, 1])
        np.testing.assert_array_equal(y["valid"][0], [1, 1, 1, 1, 0])
        np.testing.assert_array_equal(y["valid"][1], False)
        np.testing.assert_array_equal(y["adjusted"], 10 / 2**32)
        np.testing.assert_array_equal(y["exceed"], 1)

    def test_domains_exact_tails_and_thresholds(self):
        z = _perfect()
        v = z["votes"]
        v[:, :, :, :, :2] = np.array([1, -1])[:, None]
        # Twelve one-half-point gains exceed 1% but fall short of 5%.
        for i in range(12):
            v[:, i, i % 2, 0, :2] = 0
        v[:, :16, :, :, 12] = [-1, 1]
        v[:, 1:, :, :, 3] = [1, -1]
        y = audit.rebuild(z)
        np.testing.assert_array_equal(y["exceed"][:, :2], 2**20)
        np.testing.assert_array_equal(y["valid"][0], [0, 1, 1, 0, 1])
        np.testing.assert_array_equal(y["domains"][0, :, 12], [0, 0.5])
        np.testing.assert_array_equal(y["omitted"][:, 0, 3], 0)
        np.testing.assert_array_equal(y["omitted"][:, 1:, 3], 0.5 / 31)


if __name__ == "__main__":
    unittest.main()
