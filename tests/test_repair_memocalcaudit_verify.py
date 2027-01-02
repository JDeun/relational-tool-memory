"""R7836. Synthetic count, support and direct error-branch oracles."""

import unittest

import numpy as np
import rtm_repair_memocalcaudit_verify as v
from test_repair_memocalctrust_verify import _inputs
from test_repair_memofieldshift_verify import _binomial, _factorized


def _oracle_accept():
    out = np.zeros((2, 2, 5, 8))
    for i, j in np.ndindex(9, 5):
        mix, stable, independent = _factorized(i, j)
        estimated = np.array([mix, (i + j + 1) / 14, (j + 1) / 6, stable, independent])
        for drift in (0, 1):
            chance = np.zeros(5)
            for k, p in enumerate(_binomial(12, drift, 4)):
                threshold = max(0.5, (13 - k) / 14)
                chance += p * (estimated + 1e-12 >= threshold)
            for c, quality in enumerate((11, 13, 15, 17, 19)):
                for regime, prior in enumerate((quality, 30 - quality)):
                    mass = _binomial(8, prior, 20)[i] * _binomial(4, quality, 20)[j]
                    out[regime, drift, c, :5] += mass * chance
                    out[regime, drift, c, 5:] = [quality / 20 >= 1 - drift / 4, 0, 1]
    return out


def _oracle(d, z):
    accept = _oracle_accept()
    table = np.zeros((2, 2, 64, 2, 5, 9, 11))
    for actual, changed, wrong in np.ndindex(2, 2, 2):
        old, check = actual ^ changed, actual ^ wrong
        slot = 3 if changed != wrong else 2
        common = d["support"][:, check, slot, 0].sum((-1, -2)) > 0
        candidate = []
        for version, key in ((old, 0), (check, 1), (check, slot)):
            vote = z["vote"][:, :, version, key]
            candidate.append((vote == (1 - 2 * actual)) + 0.5 * (vote == 0))
        past, probe, joint = candidate
        for drift, quality in np.ndindex(2, 5):
            h = drift / 4
            q = 0.55 + 0.1 * quality
            mass = (h if changed else 1 - h) * (1 - q if wrong else q) / 2
            for regime in (0, 1):
                out = table[regime, :, :, drift, quality]
                for policy, p in enumerate(accept[regime, drift, quality]):
                    single = p * probe + (1 - p) * past
                    out[..., policy] += mass * np.where(common[:, None], joint, single)
                    if policy == 0:
                        out[..., 10] += mass * single
                out[..., 8] += mass * joint
                out[..., 9] += mass * probe
    groups = table.reshape(2, 2, 16, 4, 2, 5, 9, 11).mean(3)
    return {"accept": accept}, {
        "groups": groups,
        "overall": table.mean(2),
        "summary": table.mean((2, 3, 4)),
    }


class TestCalcAuditVerify(unittest.TestCase):
    def test_enumerated_audits_and_current_error_branches(self):
        d, z = _inputs()
        x, y = _oracle(d, z)
        metrics = v.verify(d, z, x, y)
        for key in y:
            np.testing.assert_allclose(metrics[key], y[key], rtol=0, atol=1e-14)

    def test_rate_tie_and_old_reversal(self):
        accept = v._accept()
        np.testing.assert_array_equal(accept[:, 0, :, 5], 0.0)
        np.testing.assert_array_equal(accept[0, 1, :, 5], [0, 0, 1, 1, 1])
        np.testing.assert_array_equal(accept[..., 6], 0.0)
        np.testing.assert_array_equal(accept[..., 7], 1.0)
        # Recent-only, split and known estimators cannot depend on the
        # old regime. Pooled history does depend on it.
        for k in (2, 4, 5):
            np.testing.assert_array_equal(accept[0, ..., k], accept[1, ..., k])
        self.assertGreater(abs(accept[0, ..., 1] - accept[1, ..., 1]).max(), 0.01)

    def test_no_common_and_all_common(self):
        d, z = _inputs()
        d["support"][:] = 0
        z["vote"][:] = np.array([1, -1])[:, None, None]
        z["vote"][:, ::4, :, 0] = 0
        _, y = v.reconstruct(d, z)
        g = y["groups"]
        np.testing.assert_array_equal(g[..., 0], g[..., 10])
        np.testing.assert_array_equal(g[..., 7], g[..., 9])
        np.testing.assert_allclose(g[:, :, :, 0, :, :, 6], 0.875)
        np.testing.assert_allclose(g[:, :, :, 1, :, :, 6], 0.6875)
        np.testing.assert_allclose(g[:, :, :, 1, 2, :, 5], 0.75)
        d["support"][:] = 1
        z["vote"][:, :, :, 2:] = 0
        _, result = v.reconstruct(d, z)
        np.testing.assert_array_equal(result["groups"][..., :9], 0.5)
        np.testing.assert_array_equal(result["groups"][..., 9:], g[..., 9:])

    def test_corrupt_acceptance_support_and_scores(self):
        d, z = _inputs()
        x, y = _oracle(d, z)
        with self.assertRaises(AssertionError):
            v.verify(d, z, x, dict(y, summary=y["summary"] + 0.02))
        x["accept"][1, 0, 4, 5] = 1
        with self.assertRaises(AssertionError):
            v.verify(d, z, x, y)
        d["support"][3, 0, 3, 0, 0, 1] += 1
        with self.assertRaises(AssertionError):
            v.reconstruct(d, z)
