"""Independent input, signal and cross-fitting checks for R6642."""

import json
import unittest

import numpy as np
import rtm_repair_guard_data as data
import rtm_repair_reweight_channel as channel
import rtm_repair_source_mass as population
import rtm_repair_span_data as span


def ridge(x, train, test):
    """Solve via singular values, leaving the intercept unpenalized."""
    x = x.astype(float) - x[train].mean(0, dtype=float)
    x /= np.maximum(np.sqrt((x * x).sum(1, keepdims=True)), 1e-15)
    labels = np.where(train < 48, 1.0, -1.0)
    center = x[train].mean(0)
    u, s, vt = np.linalg.svd(x[train] - center, full_matrices=False)
    w = vt.T @ ((s / (s**2 + 0.1)) * (u.T @ (labels - labels.mean())))
    return labels.mean() + (x[test] - center) @ w


class GuardDataTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.z = data.io.load(data.DEST, data.PINS[6642])

    def test_pins_and_distinct_requests(self):
        meta = json.loads(data.DEST.read_text())
        self.assertEqual(meta["run"], 6642)
        self.assertEqual(meta["registration"], data.REG)
        self.assertEqual(meta["seeds"], [644801, 644802])
        self.assertEqual(
            meta["sources"],
            [data.PINS[k] for k in (6412, 6441, 6563, 6619, 6620, 6621, 6622)],
        )
        old = data.io.load(span.train.DEST, data.PINS[6563])
        held = data.io.load(span.DEST, data.PINS[6619])
        np.testing.assert_array_equal(self.z["prefix"], held["prefix"][:120])
        self.assertEqual(len(set(held["prefix"])), 240)
        for key in ("family", "defer", "ordinary", "neutral", "past"):
            np.testing.assert_array_equal(self.z[key], old[key])
        displays = []
        for payload, offset in ((self.z, 0), (held, 120)):
            prompts = np.concatenate(
                [payload[k] for k in ("current", "literal", "ordinary")]
            )
            self.assertEqual(prompts.shape, (120, 2))
            for i, (left, right) in enumerate(prompts):
                prefix = held["prefix"][i + offset]
                self.assertTrue(left.startswith(prefix + "A. "))
                a, b, end = left[len(prefix) :].splitlines()
                self.assertTrue(b.startswith("B. "))
                self.assertEqual(end, "Answer:")
                self.assertEqual(right, prefix + f"A. {b[3:]}\nB. {a[3:]}\nAnswer:")
            displays.append(set(prompts.flat))
            self.assertEqual(len(displays[-1]), 240)
        self.assertTrue(displays[0].isdisjoint(displays[1]))
        train, test = set(), set()
        for seen, payload in ((train, self.z), (test, held)):
            seen.update(s.splitlines()[0] for s in payload["current"][:, 0])
        self.assertEqual(len(train | test), 96)

    def test_seeded_draws_and_topic_sign(self):
        source = data.io.load(channel.DEST, data.PINS[6412])
        mass = data.io.load(population.DEST, data.PINS[6441])["mass"][0]
        lookup = {
            f"{span.train.base.tools.FAMILIES[f]} update. {text}": (f, j % 2, k)
            for f, group in enumerate(span.train.PAIRS)
            for j, pair in enumerate(group)
            for k, text in enumerate(pair)
        }
        family, language, topic = np.array(
            [lookup.pop(s.splitlines()[0]) for s in self.z["current"][:, 0]]
        ).T
        self.assertFalse(lookup)
        np.testing.assert_array_equal(family, self.z["family"])
        np.testing.assert_array_equal(language, self.z["language"])
        np.testing.assert_array_equal((family + 2 * language) % 3, self.z["style"])
        for i, seed in enumerate((644801, 644802)):
            rng = np.random.default_rng(seed)
            base = rng.choice(len(mass), size=(1024, 2), p=mass / mass.sum())
            rows = np.repeat(rng.integers(48, size=1024), 4)
            ids = np.repeat(base, 4, axis=0)
            ids[2::4, 0] = ids[3::4, 0] = source["reverse"][base[:, 0]]
            ids[1::4, 1] = ids[3::4, 1] = source["reverse"][base[:, 1]]
            np.testing.assert_array_equal(self.z["row"][i], rows)
            np.testing.assert_array_equal(self.z["ids"][i], ids)
            selected = topic[rows]
            evidence = source["part"][ids[np.arange(len(ids)), selected]]
            expected = 0.5 + (0.5 - selected) * (evidence[:, 0] + evidence[:, 1])
            np.testing.assert_allclose(
                self.z["target"][i], expected, atol=1e-14, rtol=0
            )
            np.testing.assert_allclose(
                expected.reshape(-1, 4).sum(1), 2, atol=1e-13, rtol=0
            )

    def test_independent_crossfit_and_held_scores(self):
        recorded = data.io.load(span.file(6622, "gate"), data.PINS[6622])["score"]
        np.testing.assert_array_equal(
            self.z["heldScore"], recorded[:, 0, :96].reshape(2, 2, 48)
        )
        folds = np.tile(self.z["family"] % 3, 2)
        words = np.array([s.splitlines()[1] for s in self.z["prefix"][:96]])
        for j, name in enumerate(("qwen", "gemma")):
            n = 6620 + j
            x = data.io.load(span.file(n, name), data.PINS[n])["middle_mean"]
            pred = np.empty(96)
            for fold in range(3):
                test = np.flatnonzero(folds == fold)
                train = np.setdiff1d(np.arange(120), test)
                self.assertEqual(len(train), 88)
                self.assertTrue(set(words[test]).isdisjoint(words[folds != fold]))
                pred[test] = ridge(x, train, test)
            np.testing.assert_allclose(
                pred.reshape(2, 48), self.z["trainScore"][j], atol=1e-10, rtol=0
            )
            np.testing.assert_allclose(
                data.crossfit(x[:120], self.z["family"]),
                self.z["trainScore"][j],
                atol=1e-10,
                rtol=0,
            )
            full = ridge(x, np.arange(120), np.arange(120, 216))
            np.testing.assert_allclose(
                full.reshape(2, 48), self.z["heldScore"][j], atol=1e-10, rtol=0
            )

    def test_same_fold_perturbation(self):
        families = self.z["family"]
        rng = np.random.default_rng(6642)
        x = rng.normal(size=(120, 14))
        base = data.crossfit(x, families)
        for fold in range(3):
            affected = np.flatnonzero(families % 3 == fold)
            keep = affected[0]
            modified = x.copy()
            # Leave one ticket unchanged, even perturb its own other role.
            modified[affected[1:]] *= 1e4
            modified[48 + affected] += 1e5
            got = data.crossfit(modified, families)
            self.assertAlmostEqual(got[0, keep], base[0, keep], places=12)
            self.assertGreater(
                np.max(
                    np.abs(got[:, families % 3 != fold] - base[:, families % 3 != fold])
                ),
                1e-5,
            )
        self.assertRaises(ValueError, data.crossfit, x[:96], families)
        self.assertRaises(ValueError, data.crossfit, x, np.zeros_like(families))
        x[-1, -1] = np.nan
        self.assertRaises(ValueError, data.crossfit, x, families)
