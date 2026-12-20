"""Synthetic checks of the full outer-product comparator and held-only changes."""

import unittest

import numpy as np
import rtm_context_predict as p


def _normalize(rows):
    return np.stack([x / np.linalg.norm(x) if np.any(x) else x for x in rows])


def _primal(design, labels):
    """Fit augmented least squares on explicit features, with no Gram matrices."""
    signs = np.where(labels, 1.0, -1.0)
    targets = np.column_stack((signs, -signs)).ravel()
    columns = design.shape[1]
    out = np.empty(224)
    for start in range(0, 129, 8):
        stop = start + 8 if start < 128 else 224
        fit = np.setdiff1d(np.arange(128), np.arange(start, stop))
        matrix = np.vstack((design[fit], np.eye(columns)))
        rhs = np.r_[targets[fit], np.zeros(columns)]
        coef = np.linalg.lstsq(matrix, rhs, rcond=None)[0]
        out[start:stop] = design[start:stop] @ coef
    return out.reshape(112, 2)


class OuterProduct(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(893)
        self.e = rng.normal(size=(224, 4))
        self.r = rng.normal(size=(224, 3))
        self.h = rng.normal(size=(224, 5))
        self.e[4] = self.r[164] = self.h[135] = 0
        self.perm = rng.permutation(224)
        self.y = rng.integers(2, size=64, dtype=np.uint8)

    def test_explicit_outer_product_and_equal_weight_hidden_kernel(self):
        e, r, h = map(_normalize, (self.e, self.r, self.h))
        product = np.array([np.outer(a, b).ravel() for a, b in zip(e, r, strict=True)])
        joined = np.column_stack((product, h)) / np.sqrt(2)
        order = self.perm
        actual = p.outer(self.e[order], self.r[order], self.h[order], order, self.y)
        for features, scores in zip((product, joined), actual, strict=True):
            expected = _primal(features, self.y)
            direct = p.outer_score(features @ features.T, self.y)
            np.testing.assert_allclose(direct, expected, rtol=0, atol=1e-12)
            np.testing.assert_allclose(scores, expected, rtol=0, atol=1e-12)

    def test_fold_and_transfer_leakage(self):
        gram = self.e @ self.e.T
        clean = p.outer_score(gram, self.y)
        changed = self.y.copy()
        changed[24:28] ^= 1
        altered = p.outer_score(gram, changed)
        np.testing.assert_array_equal(clean[24:28], altered[24:28])
        self.assertGreater(np.max(abs(clean[64:] - altered[64:])), 1e-6)
        # No training set contains a transfer row, even for a transfer prediction.
        gram[128:, 128:] += np.eye(96) * 1000
        np.testing.assert_array_equal(clean, p.outer_score(gram, self.y))
        with self.assertRaises(ValueError):
            p.outer_score(gram, np.zeros(112))

    def test_exchange_display_order_and_only_the_matching_training_signs(self):
        rows = np.arange(224).reshape(-1, 2)
        swap = np.arange(112) % 3 == 1
        rows[swap] = rows[swap, ::-1]
        gram = self.h @ self.h.T
        expected = p.outer_score(gram, self.y)
        expected[swap] = expected[swap, ::-1]
        reordered = gram[np.ix_(rows.ravel(), rows.ravel())]
        actual = p.outer_score(reordered, self.y ^ swap[:64])
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)


def _fixture():
    rng = np.random.default_rng(638)
    perm = rng.permutation(224)
    ids = []
    for tool, question, swap in np.ndindex(28, 4, 2):
        ids.append([6 * tool + 2 + question, 6 * tool + swap, 6 * tool + 1 - swap])
    phrases = ("space", "tab", "space pad", "tab pad", "space mark", "tab mark")
    text = {
        "records": np.array(
            [f"Text: {phrases[i % 6]} {i:03d}\nMeaning:" for i in range(168)]
        ),
        "ids": np.array(ids)[perm],
        "devNotes": np.flatnonzero(np.arange(96) % 6 >= 2),
    }
    x, records = rng.normal(size=(224, 7)), rng.normal(size=(168, 7))
    e, r = p.binding.writes(x, records, text["ids"], text["devNotes"])
    head = rng.normal(size=(7, 2))
    h = np.tanh(p.binding.inputs(x, e, r))
    bad = np.tanh(p.binding.inputs(x, e, -r))
    read = {"mlpInput": x, "record_mlpInput": records, "logits": h[0] @ head}
    write = {
        "e": e,
        "r": r,
        "h": h,
        "badH": bad,
        "logits": h @ head,
        "badLogits": bad @ head,
    }
    return text, read, write, perm


class ContextIsolation(unittest.TestCase):
    def test_damage_only_flips_transfer_bindings_and_is_reversible(self):
        text, read, write, perm = _fixture()
        original = text["ids"].copy()
        clean = p.infer(text, read, write, perm)
        damaged = p.infer(text, read, write, perm, damaged=True)
        restored = p.infer(text, read, write, perm)
        np.testing.assert_array_equal(text["ids"], original)
        np.testing.assert_array_equal(restored, clean)
        np.testing.assert_allclose(damaged[:, :64], clean[:, :64], atol=1e-12, rtol=0)
        for name in ("noWrite", "baseLogits", "episode"):
            i = p.ARMS.index(name)
            np.testing.assert_allclose(damaged[i], clean[i], atol=1e-12, rtol=0)
        for name in ("outer", "cosine", "trigram"):
            i = p.ARMS.index(name)
            self.assertGreater(abs(clean[i, 64:]).max(), 1e-6)
            np.testing.assert_allclose(
                damaged[i, 64:], -clean[i, 64:], atol=1e-12, rtol=0
            )
        self.assertGreater(abs(damaged[0, 64:] - clean[0, 64:]).max(), 1e-6)

    def test_transfer_scores_cannot_affect_calibration(self):
        rng = np.random.default_rng(887)
        scores = rng.normal(size=(len(p.ARMS), 112, 2))
        before = p.prepare(scores)
        scores[:, 64:] = rng.normal(size=scores[:, 64:].shape) * 5
        after = p.prepare(scores)
        for key in ("scale", "cv"):
            np.testing.assert_array_equal(before[key], after[key])
        fixed = p.prepare(scores, before["scale"])
        self.assertIsNone(fixed["cv"])
        for key in ("prob", "pay"):
            np.testing.assert_array_equal(after[key], fixed[key])
        np.testing.assert_array_equal(after["pay"].sum(axis=1), 12)
        np.testing.assert_array_equal(after["prob"][p.ARMS.index("old")], 1)
