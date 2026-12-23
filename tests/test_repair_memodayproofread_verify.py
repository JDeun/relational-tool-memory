"""Check additional clean probes, alternating sources and per-policy bounds."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodayproofread_policy as policy
import rtm_repair_memodayproofread_score as scoring
import rtm_repair_memodayproofread_verify as verify
import rtm_repair_memodayridgegate_policy as reader
import rtm_repair_memodaytransfer_service as service

SEED = 114


def toy():
    rng = np.random.default_rng(53)
    inputs = service.inputs(SEED, SEED + 1)
    source = service.labels(SEED)["source"]
    reports = np.stack(
        [rng.permutation([[0, 0], [0, 1], [1, 0], [1, 1]]) for _ in source]
    )
    truth = {
        "source": source,
        "truth": reports,
        "target": reports[np.arange(64), :, source],
    }
    choice = inputs["choice"][0].copy()
    choice[::6] ^= 1
    obs = {
        "calls": inputs["calls"][0],
        "histories": inputs["histories"],
        "changed": inputs["changed"],
    }
    params = {
        "mean": rng.normal(size=(2, 2, 4, 4)),
        "scale": rng.uniform(0.2, 3, (2, 2, 4, 4)),
        "one": rng.normal(size=(2, 2, 4, 4)),
        "dual": rng.normal(size=(2, 2, 4, 8)),
        "weight": np.array([0.85, 0.55, 0.95]),
    }
    panel = []
    predictions = []
    for i in (0, 1):
        raw = {
            "scores": rng.normal(size=(64, 7, 4, 2, 2)),
            "directScores": rng.normal(size=(64, 2, 4, 2, 2)),
        }
        panel.append(raw)
        model = {key: params[key][i] for key in ("mean", "scale", "one", "dual")}
        predictions.append(reader.predict(raw, choice, np.full(64, 0.5), model))
    values = np.stack(predictions)
    fixed = {
        "pred": rng.integers(2, size=(2, 64, 8, 2, 4)),
        "rebuild": rng.integers(2, size=(2, 64, 2, 4)),
    }
    return truth, {
        8873: obs,
        8874: {"choice": choice},
        8875: panel[0],
        8876: panel[1],
        8877: fixed,
        8880: params,
        8881: {"values": values, "pred": (values > 0).astype(np.int64)},
    }


class ProofreadVerifyTest(unittest.TestCase):
    def setUp(self):
        truth, snapshots = toy()
        self.snapshots = snapshots
        pins = {k: str(k) for k in (*snapshots, 8884, 8885)}
        self.enterContext(patch.object(verify.bulletin, "SEED", SEED))
        self.enterContext(patch.object(verify.bulletin, "labels", return_value=truth))
        self.enterContext(patch.object(verify.data, "PINS", pins))
        for module in (verify.data, verify.bulletin, verify.ridge):
            self.enterContext(
                patch.object(module, "read", side_effect=snapshots.__getitem__)
            )
        snapshots[8884] = policy.report()[1]
        snapshots[8885] = scoring.summarize(
            snapshots[8884], verify.data.responses(), truth
        )

    def test_replay_and_perturbed_interval(self):
        meta, flags = verify.report()
        self.assertEqual(meta["run"], 8886)
        np.testing.assert_array_equal(flags["reproduced"], True)
        self.snapshots[8885]["ci"][1, 0, 0] += 0.01
        with self.assertRaisesRegex(AssertionError, "ci"):
            verify.report()

    def test_probe_is_true_diagnostic_offer_and_unqueried_rows_stay_empty(self):
        lock = self.snapshots[8884]
        for selected in (0, 1):
            i = np.flatnonzero(lock["selected"] == selected)[0]
            lock["probe"][i, 2] += 1
            with self.assertRaisesRegex(AssertionError, "probe"):
                verify.report()
            lock["probe"][i, 2] -= 1

    def test_priority_tie_draw_and_existing_selected_prediction(self):
        mask = self.snapshots[8884]["selected"]
        mask[:8] = np.roll(mask[:8], 1)
        with self.assertRaisesRegex(AssertionError, "selected"):
            verify.report()
        mask[:8] = np.roll(mask[:8], -1)
        self.snapshots[8881]["pred"][0, 2, 0, 1, 2] ^= 1
        with self.assertRaisesRegex(AssertionError, "selected one"):
            verify.report()

    def test_rebuilt_opposite_source_is_checked_separately(self):
        responses = verify.data.responses()
        responses["rebuild"][0, 1, 4, 0, 1] ^= 1
        with self.assertRaisesRegex(AssertionError, "trained reversal"):
            verify.verify_responses(
                responses, self.snapshots[8880], self.snapshots[8874]["choice"]
            )

    def test_hindsight_never_selects_per_request(self):
        choice = np.zeros(64, dtype=np.int64)
        stages = verify._stages(choice, choice, 1 - choice)
        pred = np.zeros((64, 4, 2, 4), dtype=np.int64)
        pred[:, :, 1] = 1
        target = np.tile([0, 0, 1, 1], (64, 1))
        row = verify.analyze(pred, pred[:, 2, ::-1], stages, target)
        np.testing.assert_array_equal(row["hindsight"], 128)
        np.testing.assert_array_equal(row["improved"][:, 2], 16)
        np.testing.assert_array_equal(row["harmed"][:, 2], 16)
        self.assertEqual(row["damagedMatch"], 256)
        self.assertEqual(row["restoredMatch"], 256)
