"""Selective answering with artificial paired margins and probability histories."""

import unittest

import numpy as np

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    from rtm_repair_memodaydory_defer import project
    from rtm_repair_memodaydory_defercheck import verify

eq = np.testing.assert_array_equal


def fixture():
    rng = np.random.default_rng(2857)
    scores = rng.integers(-4, 5, (7, 8, 4, 2)).astype(np.float32)
    old = rng.choice(np.array([-1, 1], np.int8), size=(3, 32))
    p = rng.integers(0, 9, (3, 3, 2, 2, 32)) / 8
    return scores, old, np.concatenate((p, p), axis=3)


def bank(old, prob):
    # Other probe policies must not influence the replay.
    return {"old": old, "prob": np.stack((prob, 1 - prob, prob * 0), axis=-2)}


@unittest.skipIf(torch is None, "requires torch")
class SelectiveAnswering(unittest.TestCase):
    def test_repeated_and_restored(self):
        scores, old, prob = fixture()
        first = project(scores, old, prob)
        second = project(scores.copy(), old.copy(), prob.copy())
        self.assertEqual(first["pred"].shape, (7, 3, 3, 2, 4, 2, 32))
        self.assertEqual(first["keep"].shape, (5, *first["pred"].shape))
        eq(first["index"], np.random.default_rng(976404).permutation(32))
        for key in ("pred", "keep"):
            x = first[key]
            self.assertEqual(x.dtype, np.bool_)
            eq(x, second[key])
            eq(x[..., :2, :, :], x[..., 2:, :, :])
        eq(first["keep"].sum(-1), 24)
        verify(bank(old, prob), scores, first)

    def test_all_ties_choose_larger_rank(self):
        scores, old, prob = fixture()
        scores.fill(0)
        prob.fill(0.5)
        out = project(scores, old, prob)
        eq(out["pred"], False)
        rng = np.random.default_rng(976405)
        for h in range(len(old)):
            rank = rng.permutation(32)
            keep = out["keep"][:, :, h]
            eq(keep, np.broadcast_to(rank >= 8, keep.shape))

    def test_half_probability_and_zero_margin(self):
        scores, old, prob = fixture()
        old.fill(1)
        prob.fill(0.5)
        scores[..., 0] = 0
        scores[..., 1] = np.arange(1, 33).reshape(8, 4)
        out = project(scores, old, prob)
        # At p=1/2 orientation zero still uses A, with zero predicting No.
        # Its weighted rank is minus B/2. Switching to B gives plus B/2.
        eq(out["pred"][..., 0, :], False)
        eq(out["pred"][..., 1, :], True)
        for orientation in (0, 1):
            expected = out["index"] >= 8 if orientation else out["index"] < 24
            subset = out["keep"][4, ..., orientation, :]
            eq(subset, np.broadcast_to(expected, subset.shape))
        eq(out["keep"][4], out["keep"][3])

    def test_certain_source_and_orientation(self):
        scores, old, prob = fixture()
        prob[..., ::2] = 0.0
        prob[..., 1::2] = 1.0
        out = project(scores, old, prob)
        eq(out["keep"][2], out["keep"][4])
        eq(out["keep"][3], out["keep"][4])
        eq(out["keep"][0], out["keep"][1])
        reversed_old = project(scores, -old, prob)
        renamed = project(scores[..., ::-1], -old, prob)
        for key in ("pred", "keep"):
            eq(out[key][..., ::-1, :], reversed_old[key])
            eq(out[key], renamed[key])

    def test_orientation_and_flip_threshold(self):
        scores, old, prob = fixture()
        scores[..., 0] = -1
        scores[..., 1] = 1
        prob[..., :3] = [np.nextafter(0.5, 0), 0.5, np.nextafter(0.5, 1)]
        out = project(scores, old, prob)
        selected_b = (old[:, None, None, None, :] < 0) ^ (prob > 0.5)
        expected = np.stack((selected_b, ~selected_b), axis=-2)
        eq(out["pred"], np.broadcast_to(expected, out["pred"].shape))
        verify(bank(old, prob), scores, out)

    def test_shuffle_moves_only_trust(self):
        scores, old, prob = fixture()
        scores[..., 0] = 2
        scores[..., 1] = -2
        prob[:] = np.arange(32) / 64
        out = project(scores, old, prob)
        # Equal opposite margins give confidence 2 * (2q - 1) in both
        # orientations. The top 24 sites then have the lowest p.
        eq(out["keep"][1], out["keep"][4])
        rng = np.random.default_rng(976406)
        for h in range(len(old)):
            selected = out["keep"][3, :, h]
            expected = rng.permutation(32) < 24
            eq(selected, np.broadcast_to(expected, selected.shape))

    def test_reject_silent_mask_swap(self):
        scores, old, prob = fixture()
        raw = project(scores, old, prob)
        # Preserve both the answer budget and repair/rollback equality.
        altered = raw["keep"].copy()
        one = altered[4, 3, 0, 1, 0, 1, 0]
        indices = [np.flatnonzero(one)[0], np.flatnonzero(~one)[0]]
        for phase in (1, 3):
            altered[4, 3, 0, 1, 0, phase, 0, indices] ^= True
        eq(altered.sum(-1), 24)
        with self.assertRaises((AssertionError, ValueError)):
            verify(bank(old, prob), scores, raw | {"keep": altered})

    def test_invalid_frozen_outputs(self):
        scores, old, prob = fixture()
        raw = project(scores, old, prob)
        for key, damaged in (
            ("index", raw["index"][::-1]),
            ("keep", raw["keep"].astype(np.uint8)),
            ("pred", ~raw["pred"]),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                verify(bank(old, prob), scores, raw | {key: damaged})

    def test_reject_malformed(self):
        for field, value in ((0, np.inf), (1, 0), (2, -0.1), (2, 1.01), (2, np.nan)):
            args = fixture()
            args[field].flat[0] = value
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                project(*args)
        scores, old, prob = fixture()
        for args in (
            (scores.astype(np.float64), old, prob),
            (scores, old[:, :-1], prob),
            (scores, old.astype(np.int32), prob),
            (scores, old, prob.astype(np.float32)),
            (scores, old, prob[..., :-1]),
        ):
            with self.assertRaises(ValueError):
                project(*args)
        prob[0, 1, 0, 2, 0] += 1 / 32 if prob[0, 1, 0, 2, 0] < 1 else -1 / 32
        with self.assertRaises((ValueError, AssertionError)):
            project(scores, old, prob)

    def test_score_audit(self):
        from unittest.mock import patch

        from rtm_repair_memodaydory_deferaudit import audit
        from rtm_repair_memodaydory_deferscore import evaluate

        scores, old, prob = fixture()
        data = bank(old, prob)
        data["truth"] = np.stack([old, -old], axis=1)
        sealed = project(scores, old, prob)
        rng = np.random.default_rng(142005)
        labels = (
            rng.permutation(np.repeat([0, 1], 4)),
            rng.integers(2, size=(8, 2)),
            rng.permutation(32).reshape(8, 4),
        )

        def test_targets(b, index):
            constant, flip, order = labels
            ids = order.ravel()[index]
            fixed = ids // 2 % 2 == 1
            pair = (b["truth"] < 0)[:, :, None, :] ^ np.array([False, True])[:, None]
            key = np.where(fixed, constant[ids // 4] == 0, flip[ids // 4, 0] == pair)
            source = (b["prob"][..., 0, :] > 0.5) == (old[:, None, :] != b["truth"])[
                :, None, :, None, :
            ]
            return key, fixed, ids % 2 == 1, source.sum(-1).mean((0, 2))

        rows = evaluate(data, sealed, labels)
        with patch(
            "rtm_repair_memodaydory_deferaudit._targets", side_effect=test_targets
        ):
            self.assertTrue(audit(data, **sealed, metrics=rows)["reproduced"])
            for key in ("hits", "common", "coverage", "delta", "minCI"):
                bad = rows.copy()
                bad[key] = rows[key].copy()
                bad[key].flat[0] += 0.25
                with self.assertRaises(AssertionError):
                    audit(data, **sealed, metrics=bad)
