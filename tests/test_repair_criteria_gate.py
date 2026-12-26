"""Check applicability cues, factor composition and the provenance of held states."""

import json
import unittest

import numpy as np
import rtm_repair_criteria_data as data
import rtm_repair_criteria_policy as model
import rtm_repair_criteria_verify as verify
import rtm_repair_ordinal_score as before
from rtm_prefix_locks import PINS


class CriteriaGateTests(unittest.TestCase):
    def test_word_counts_vs_ordinal_key(self):
        for frame in (data.old.suffix, data.suffix):
            for language in range(2):
                for cue in range(2):
                    a, b = [frame(language, j, cue) for j in range(2)]
                    self.assertEqual(data.old.grams(a), data.old.grams(b))
                    self.assertEqual(len(a), len(b))
                    self.assertEqual(verify.parse(a), [not cue, True, not cue])
                    self.assertEqual(verify.parse(b), [bool(cue), False, not cue])
        with self.assertRaises(ValueError):
            verify.parse("No cue")

    def test_balanced_permutation(self):
        restore = np.random.default_rng(12).permutation(96).reshape(24, 2, 2)
        y = model.targets(restore)
        np.testing.assert_array_equal(y[:, 0], y[:, 1] * y[:, 2])
        np.testing.assert_array_equal(y.sum(0), 0)
        perfect = y[:, 0][restore]
        language = np.arange(24) % 2
        passed = before.grade(perfect[None, None], language)
        self.assertTrue(passed["checks"].all())
        flat = before.grade(np.ones((1, 1, 24, 2, 2)), language)
        self.assertFalse(flat["joint"].any())
        np.testing.assert_array_equal(flat["rates"][..., 3], 0.5)

    def test_composition_and_fit(self):
        rng = np.random.default_rng(131)
        x = rng.normal(size=(96, 8))
        hold = rng.normal(size=(10, 8))
        truth = rng.choice([-1, 1], size=(96, 3))
        expected = verify.solve(x, hold, truth)
        raw, w, mean = model.fit(x, hold, truth)
        np.testing.assert_allclose(raw, expected, rtol=0, atol=1e-12)
        changed = hold.copy()
        changed[1:] *= 100
        rerun, u, mu = model.fit(x, changed, truth)
        for a, b in ((w, u), (mean, mu), (raw[0], rerun[0])):
            np.testing.assert_array_equal(a, b)

    def test_corrected_capture_metadata(self):
        sources = {
            6611: (6532, 6605),
            6612: (6611, 6429),
            6613: (6611, 6430),
            6614: (6594, 6605, 6606, 6607, 6611, 6612, 6613),
        }
        for n, label in enumerate(("data", "qwen", "gemma", "policy"), 6611):
            path = data.file(n, label)
            info = json.loads(path.read_text())
            self.assertEqual(info["registration"], data.REG)
            self.assertEqual(info["sources"], [PINS[i] for i in sources[n]])
            self.assertEqual(data.io.sha(path), PINS[n])
            self.assertEqual(data.io.sha(path.with_suffix(".npz")), info["raw"])
        train = data.io.load(data.old.DEST, PINS[6605])
        fresh = data.io.load(data.DEST, PINS[6611])

        def bodies(d):
            return {x.splitlines()[0] for x in d["prefix"]}

        self.assertEqual(len(bodies(train) | bodies(fresh)), 48)
        self.assertEqual(len(set(fresh["prefix"])), 192)
