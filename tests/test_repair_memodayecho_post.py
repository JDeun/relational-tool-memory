"""Synthetic echo-channel checks with no persisted evaluation records."""

import unittest
from types import SimpleNamespace

import numpy as np
from rtm_repair_memodayecho_extra import collect
from rtm_repair_memodayecho_policy import _extra, evaluate
from rtm_repair_memodayecho_post import verify
from rtm_repair_memodayflow_check import _rebuild
from rtm_repair_memodaythird_plan import plan
from rtm_repair_memomatrix_data import simulate


def _trial():
    test = (71131, 8, 12, 0.125, 0.08, 0.92)
    _, streams, length, *_ = test
    n = streams * length
    panel, truth = _rebuild(*test)
    public = {**panel, **plan(panel, length)}
    extra = collect(panel, public, *test)
    rng = np.random.default_rng(351)
    inputs = {8497: public, 8498: {"extra": extra}}
    for run in (8499, 8500):
        inputs[run] = {"logits": rng.normal(size=(3, n, 22, 4)).astype(np.float32)}
    data = SimpleNamespace(
        read=inputs.__getitem__,
        TEST=test,
        REG="synthetic",
        MODELS=("a", "b"),
        PINS={k: str(k) for k in inputs},
        panel=lambda d: {k: d[k] for k in panel},
    )
    metadata, policy = evaluate(data, 8497)
    assert metadata["run"] == 8501 and metadata["sources"] == list(data.PINS.values())
    return data, policy, truth


class EchoPostTest(unittest.TestCase):
    def test_ambiguous_echo_and_clean_response(self):
        # The target and fresh SKU 2 both expose the same fair retention
        # bit. Seeing 1 is compatible with a fresh answer or an echo of 1.
        h = np.zeros((3, 8), dtype=int)
        h[:, [2, 4]] = 1
        panel = {
            "a": np.zeros((3, 4, 8), dtype=int),
            "h": h,
            "probes": np.tile([0, 1], (3, 1)),
            "receipts": np.zeros((3, 2), dtype=int),
            "item": np.full(3, 4),
        }
        forecast = {
            "filter": np.tile([0.5, 0.5, 0, 0], (3, 1)),
            "prior": np.full(3, 0.5),
        }
        sku = np.full(3, 2)
        got = _extra(panel, sku, np.array([[1, 0, -1]]), forecast, 0.1, 0.9)
        np.testing.assert_array_equal(got[0], forecast["filter"])
        np.testing.assert_allclose(
            got[1], [[1 / 3, 2 / 3, 0, 0], [1, 0, 0, 0], [0.5, 0.5, 0, 0]]
        )
        with self.assertRaises(ValueError):
            _extra(panel, sku, np.array([[2, 0, -1]]), forecast, 0.1, 0.9)

    def test_sql_receipts_and_seed_blind_forecasts(self):
        data, policy, truth = _trial()
        public, extra = data.read(8497), data.read(8498)["extra"]
        stale, changed = verify(public, extra, policy, truth, data.TEST)
        seed, streams, length, *_ = data.TEST
        n = streams * length
        mask = public["selected"][0]
        coin = np.random.default_rng(seed + 2).random(n) < 0.5
        np.testing.assert_array_equal(stale, coin & mask)
        fresh = simulate(seed, n, True)["y"][np.arange(n), truth["fork"], public["sku"]]
        np.testing.assert_array_equal(changed, mask & (fresh != extra[0]))
        self.assertTrue(
            changed.any() and (stale & ~changed).any() and (mask & ~stale).any()
        )
        for key in ("trainExtra", "testExtra"):
            np.testing.assert_allclose(policy[key].sum(axis=-1), 1.0)
            np.testing.assert_array_equal(policy[key][0, ~mask], policy[key][1, ~mask])
        data.TEST = (seed + 81, *data.TEST[1:])
        _, same = evaluate(data, 8497)
        for k in policy:
            np.testing.assert_array_equal(policy[k], same[k])

    def test_ties_and_corrupted_records(self):
        data, policy, truth = _trial()
        public, extra = data.read(8497), data.read(8498)["extra"]
        choice = policy["choice"]
        for row in np.flatnonzero(public["selected"][0]):
            zero = np.flatnonzero(policy["trainExtra"][1, row] == 0)
            if len(zero) >= 2:
                break
        else:
            self.fail("Expected two impossible days in the synthetic example")
        a, b = zero[:2]
        choice[0, 0, row, [2, 1, 24]] = [a, b, b]
        verify(public, extra, policy, truth, data.TEST)
        for col in range(19, 25):
            choice[0, 0, row, col] ^= 1
            with self.subTest(col=col), self.assertRaises(AssertionError):
                verify(public, extra, policy, truth, data.TEST)
            choice[0, 0, row, col] ^= 1
        for key in ("trainExtra", "testExtra"):
            changed = policy[key].copy()
            changed[1, row, 0] += 1e-5
            with self.assertRaises(AssertionError):
                verify(public, extra, {**policy, key: changed}, truth, data.TEST)
        for i in (row, np.flatnonzero(extra[0] == -1)[0]):
            invalid = extra.copy()
            invalid[0, i] = (invalid[0, i] + 1) % 4
            with self.assertRaises(AssertionError):
                verify(public, invalid, policy, truth, data.TEST)
