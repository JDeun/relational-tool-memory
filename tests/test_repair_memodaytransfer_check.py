"""Compare the independent reconstruction to alternate-seed SQL trials."""

import unittest

import numpy as np
from rtm_repair_memodaytransfer_check import check_service
from rtm_repair_memodaytransfer_service import inputs, labels

_SEED = 340
_TIES = 653


class TestTransferCheck(unittest.TestCase):
    def test_independent_reproduction(self):
        for seed, ties in ((_SEED, _TIES), (74, 27), (85, 27), (85, 32)):
            with self.subTest(seed=seed, ties=ties):
                self.assertIsNone(
                    check_service(
                        inputs(seed, ties), labels(seed), seed=seed, ties=ties
                    )
                )

    def test_tampered_field(self):
        obs, truth = inputs(_SEED, _TIES), labels(_SEED)
        for panel in (obs, truth):
            for key in panel:
                with self.subTest(key=key):
                    original = panel[key]
                    changed = original.copy()
                    changed.flat[-1] ^= 1
                    panel[key] = changed
                    with self.assertRaisesRegex(AssertionError, key):
                        check_service(obs, truth, _SEED, _TIES)
                    panel[key] = original

    def test_wrong_draws_shapes_or_leaked_labels(self):
        obs, truth = inputs(_SEED, _TIES), labels(_SEED)
        for seed, ties in ((_SEED + 1, _TIES), (_SEED, _TIES + 1)):
            with self.assertRaises(AssertionError):
                check_service(obs, truth, seed, ties)
        for bad in (obs["changed"].astype(np.bool_), obs["changed"].reshape(8, 8)):
            with self.assertRaises(AssertionError):
                check_service({**obs, "changed": bad}, truth, _SEED, _TIES)
        with self.assertRaises(ValueError):
            check_service({**obs, "source": truth["source"]}, truth, _SEED, _TIES)
        with self.assertRaises(ValueError):
            check_service(obs, {"source": truth["source"]}, _SEED, _TIES)
