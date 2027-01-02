"""Synthetic SQL replays and paired-world checks for R9018."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodayprobevalue_score as score
import rtm_repair_memodayprobevalue_verify as audit
from rtm_repair_memodaypriority_sql import Service

eq = np.testing.assert_array_equal


def panels():
    p = np.full((3, 512, 7, 64), 0.5)
    p[:, :256, [1, 2, 4, 5, 6], 0] = 1
    p[1, 255, 5, 0] = 0.5 + 1e-12
    p[2, 255, 2, 0] = 0.5
    groups = np.zeros((3, 512, 7, 8), dtype=bool)
    for arm, count in enumerate((4, 2, 0, 4, 1, 3, 4)):
        groups[:, :, arm, 4 - count : 8 - count] = True
    return {"prob": p, "selected": groups}, np.zeros((3, 512, 64), dtype=np.int64)


def small_worlds():
    seeds = np.array([11, 123])
    rng = np.random.default_rng(811)
    actions = np.argsort(rng.random((2, 8, 8)), axis=-1)[..., :3]
    order = np.argsort(rng.random((2, 8)), axis=-1)
    errors = (np.argsort(rng.random((2, 24)), axis=-1) < 6).reshape(2, 8, 3)
    obs = {"seeds": seeds, "actions": actions, "order": order, "corrupt": errors}
    selected = np.zeros((3, 2, 7, 8), dtype=bool)
    selected[..., :4] = True
    selected[:, :, 2, :2] = False
    selected[:, :, 2, 4:6] = True
    observed = np.zeros((3, 2, 7, 8, 3), dtype=np.int64)
    for r, w in np.ndindex(3, 2):
        with Service(seeds[w], r) as db:
            for g, t in np.ndindex(8, 3):
                ask = selected[r, w, :, g] | (t < 2)
                if ask.any():
                    row = db.query(8 * g + actions[w, g, t], 0, errors[w, g, t])
                    observed[r, w, ask, g, t] = 1 if row[2] == row[1] else -1
    return obs, {"selected": selected, "observed": observed}


class ProbeValueAuditTest(unittest.TestCase):
    def test_budget_and_no_reads_of_skipped_probes(self):
        obs, lock = small_worlds()
        calls = []
        original = Service.query

        def query(db, policy, attempt, corrupt):
            calls.append((policy, attempt))
            return original(db, policy, attempt, corrupt)

        with patch.object(Service, "query", query):
            count = audit._replay(obs, lock)
        eq(count, 20)
        self.assertEqual(len(calls), 3 * 2 * 7 * 20)
        self.assertTrue(all(attempt == 0 for _, attempt in calls))
        for r, w, k in np.ndindex(3, 2, 7):
            start = ((2 * r + w) * 7 + k) * 20
            asked = {policy for policy, _ in calls[start : start + 20]}
            for g in range(8):
                address = 8 * g + obs["actions"][w, g, 2]
                self.assertEqual(address in asked, lock["selected"][r, w, k, g])

    def test_wrong_signed_reply_and_hidden_third(self):
        obs, lock = small_worlds()
        lock["observed"][1, 1, 2, 5, 2] *= -1
        with self.assertRaisesRegex(AssertionError, "replay"):
            audit._replay(obs, lock)
        lock["observed"][0, 0, 0, 7, 2] = -1
        with self.assertRaisesRegex(ValueError, "unmasked"):
            audit._replay(obs, lock)

    def test_invalid_observation_inputs(self):
        obs, lock = small_worlds()
        for key, value in (
            ("order", np.zeros_like(obs["order"])),
            ("corrupt", np.zeros_like(obs["corrupt"])),
            ("actions", np.zeros_like(obs["actions"])),
            ("target", np.zeros(1)),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit._replay(obs | {key: value}, lock)
        lock["selected"][1, 0, 3, [0, 5]] ^= True
        with self.assertRaisesRegex(AssertionError, "shared"):
            audit._replay(obs, lock)
        lock["selected"][1, 0, 6, 0] = False
        with self.assertRaisesRegex(ValueError, "four"):
            audit._replay(obs, lock)

    def test_agreement_and_exact_gate_cutoffs(self):
        lock, source = panels()
        result = audit.check(lock, source, score.summarize(lock, source))
        eq(result["agreement"][0], [4, 2, 0, 4, 1, 3, 4])
        eq(result["delta"][0], [0, 0.5, 0.5, 0, 0.5, 0.5, 0.5])
        eq(result["passed"], [True, True, False])
        eq(result["strong"], [True, False, False])

    def test_shared_world_lower_bound_veto(self):
        lock, source = panels()
        p = lock["prob"]
        p[0, :, 1:3] = 0.5
        p[0, :5, 1:3] = 1
        p[0, 5, 0] = 1
        result = audit.check(lock, source, score.summarize(lock, source))
        eq(result["delta"][0, 1:3], 0.5)
        self.assertLessEqual(result["ci"][0, 1, 0], 0)
        self.assertFalse(result["passed"][0])

    def test_synthetic_report_and_corrupt_outputs(self):
        lock, source = panels()
        rng = np.random.default_rng(57)
        lock["prob"][0] = rng.random(lock["prob"][0].shape)
        source[:] = rng.integers(2, size=source.shape)
        result = score.summarize(lock, source)
        rows = {9014: {"seeds": np.arange(512)}, 9016: lock, 9017: result}
        pins = {n: str(n) for n in range(9014, 9018)}
        with (
            patch.object(audit.data, "read", side_effect=rows.__getitem__),
            patch.object(audit.data, "PINS", pins),
            patch.object(audit.data, "labels", return_value=source) as labels,
            patch.object(
                audit, "_replay", return_value=np.full((3, 512, 7), 20)
            ) as replay,
        ):
            meta, checked = audit.report()
            self.assertEqual(meta["run"], 9018)
            self.assertEqual(meta["sources"], list(pins.values()))
            eq(checked["calls"], 71680)
            eq(checked["passed"], result["passed"])
            labels.reset_mock()
            replay.side_effect = ValueError("Bad trace")
            with self.assertRaisesRegex(ValueError, "trace"):
                audit.report()
            labels.assert_not_called()
        for key, value in result.items():
            with self.subTest(key=key):
                bad = ~value if value.dtype.kind == "b" else value + 1
                with self.assertRaisesRegex(AssertionError, key):
                    audit.check(lock, source, result | {key: bad})
