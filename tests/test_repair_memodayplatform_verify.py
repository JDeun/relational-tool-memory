"""Independent platform replay with synthetic sources, answers and timing."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodayplatform_extra as extra
import rtm_repair_memodayplatform_policy as policy
import rtm_repair_memodayplatform_score as score
import rtm_repair_memodayplatform_verify as verify


def fixture():
    p = np.arange(64)
    source = p % 2
    future = np.tile([6, 3], (64, 4, 1))
    truth = {"source": source, "target": future[p, :, source]}
    histories = np.tile([2, 3, 2], (64, 2, 1))
    histories[..., 2] += source[:, None]
    changed = (p % 8 < 4).astype(np.int64)
    calls = np.zeros(64, dtype=np.int64)
    for block, order in enumerate(extra.shuffle(882602)):
        calls[8 * block + order[order < 4][:3]] = 1
    observed = np.full((64, 3), -1)
    observed[calls == 1] = np.column_stack((source * 0, source * 0 + 1, source))[
        calls == 1
    ]
    probe = verify.data.corrupt(observed, calls, np.random.default_rng(882603))
    obs = {
        "future": future,
        "histories": histories,
        "calls": calls,
        "changed": changed,
        "probe": probe,
    }
    ties = extra.shuffle(882604)
    rows = [extra.route(histories, changed, calls, r, ties) for r in probe]
    ep = {
        k: np.stack([r[i] for r in rows])
        for i, k in enumerate(("choice", "paired", "weight"))
    }
    ep["order"] = extra.shuffle(882605)
    bits = ep["choice"][1]
    logits = np.zeros((64, 9, 4, 8))
    logits[:, 0, :, 6] = 2
    logits[:, 1, :, 6] = 3
    logits[:, 2, :, 6] = 1
    logits[:, 3, :, 6] = 1
    logits[:, 4, :, 3] = 1
    logits[:, 5] = logits[:, 8] = logits[p, 2 - bits]
    logits[:, 6] = logits[:, 7] = logits[p, 1 + bits]
    arithmetic = (5 * (p % 8) + p // 8) % 8
    math = np.repeat(np.eye(8)[arithmetic, None], 9, axis=1)
    decoded, explicit = policy.decode(logits, math, np.sort(future, axis=-1))
    decoded["pred"] = policy.route(
        future, ep["choice"], ep["paired"], decoded, explicit
    )
    timed = np.zeros((8, 64, 4, 2, 8))
    width = np.zeros((8, 64), dtype=int)
    for arm in range(1, 8):
        offset = {4: 3, 5: 0}.get(arm, 1)
        pair = (
            ep["paired"][1, min(arm, 3) - 1] if arm < 6 else np.full(64, int(arm == 7))
        )
        width[arm] = 1 + pair
        timed[arm, :, :, 0] = logits[p, offset + bits] if offset else logits[:, 0]
        timed[arm, :, :, 1] = logits[p, offset + 1 - bits] if offset else logits[:, 0]
        timed[arm, pair == 0, :, 1] = 0
    energy = np.tile([10, 1010], (8, 8, 1))
    energy[0] = -1
    raw = {
        "scores": logits,
        "mathScores": math,
        "arithmetic": arithmetic,
        "timedPred": decoded["pred"][1].copy(),
        "timedScores": timed,
        "tokens": width * 40,
        "cacheBytes": width * 800,
        "peakExtra": width * 1500,
        "cpuMs": width * 0.2,
        "wallMs": width + 0.1,
        "forwards": (width > 0).astype(int) * 2,
        "mJ": energy,
        "order": ep["order"],
    }
    return obs, ep, truth, raw, decoded


class PlatformVerifyTest(unittest.TestCase):
    def setUp(self):
        self.obs, self.ep, self.truth, self.raw, self.lock = fixture()

    def test_replay_report_and_detect_altered_diagnostic(self):
        lock = {k: np.stack([v, v]) for k, v in self.lock.items()}
        result = score.summarize(
            self.obs["future"], [self.raw, self.raw], self.ep, lock, self.truth
        )
        panels = dict(
            enumerate([self.obs, self.ep, self.raw, self.raw, lock, result], 8826)
        )
        with (
            patch.object(verify.data, "read", side_effect=panels.__getitem__),
            patch.object(verify.data, "PINS", {n: str(n) for n in panels}),
            patch.object(verify.data, "labels", return_value=self.truth),
        ):
            meta, verified = verify.report()
            self.assertEqual(meta["run"], 8832)
            np.testing.assert_array_equal(verified["reproduced"], True)
            lock["pred"][0, 2, 4, 34, 1] ^= 1
            with self.assertRaisesRegex(AssertionError, "pred"):
                verify.report()

    def test_noisy_reply_and_allocation_tampering(self):
        verify.evidence(self.obs, self.ep, self.truth)
        self.ep["paired"][2, 2, 3] ^= 1
        with self.assertRaises(AssertionError):
            verify.evidence(self.obs, self.ep, self.truth)
        self.ep["paired"][2, 2, 3] ^= 1
        self.obs["probe"][1, np.flatnonzero(self.obs["calls"])[0], 2] ^= 1
        with self.assertRaises(AssertionError):
            verify.evidence(self.obs, self.ep, self.truth)

    def test_first_row_fixed_even_when_second_source_is_selected(self):
        i = np.flatnonzero(self.ep["choice"][1])[0]
        self.raw["timedScores"][7, i] = self.raw["timedScores"][7, i, :, ::-1, :].copy()
        with self.assertRaisesRegex(AssertionError, "timedPred"):
            verify.decode(self.raw, self.obs["future"], self.ep)

    def test_control_must_match_pair_allocation(self):
        self.raw["tokens"][4, 3] += 1
        with self.assertRaisesRegex(AssertionError, "tokens"):
            verify.decode(self.raw, self.obs["future"], self.ep)

    def test_cost_gate_fails_on_missing_group(self):
        self.raw["timedPred"][3] = self.truth["target"]
        self.raw["timedPred"][1:3] = 9 - self.truth["target"]
        self.raw["timedPred"][1:3, :4] = self.truth["target"][:4]

        def compare():
            return verify.resources(
                self.raw, self.truth["target"], self.lock["pred"][1]
            )

        self.assertTrue(compare()["passed"])
        self.raw["mJ"][2, 2] = [100, 100]
        checked = compare()
        self.assertFalse(checked["passed"])
        self.assertEqual(checked["joulesPerCorrect"][2], -1)
