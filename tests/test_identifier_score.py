"""End-to-end synthetic transfer test using no new tool responses or model artifacts."""

import unittest

import numpy as np
import rtm_identifier_plan as frozen
import rtm_identifier_score as score
import test_identifier_predict as fixture


class TestIdentifierScore(unittest.TestCase):
    def example(self):
        obj = fixture.TestIdentifierPredict()
        obj.setUp()
        obj.v["badLogits"] = obj.v["logits"].copy()
        values = frozen.compute(obj.text, obj.v)
        return {k: np.stack([v, v]) for k, v in values.items()}

    def test_end_to_end(self):
        plan = self.example()
        mask = np.stack([plan["mask"], plan["uncertain"]]).reshape(-1, 2, 48)
        rng = np.random.default_rng(909)
        y = rng.integers(0, 2, size=48)
        truth = np.array([[y, 1 - y], [1 - y, y]])
        events = {
            "reply": np.where(mask[:, :, None], np.arange(2)[:, None], 2),
            "truth": truth,
        }
        s = score.evaluate(plan, events)
        self.assertEqual(s["post"].shape, (2, 2, len(frozen.pred.ARMS)))
        np.testing.assert_allclose(
            s["before"][:, :, frozen.pred.ARMS.index("neutral")], 0.25
        )
        np.testing.assert_array_equal(s["count"][0], s["count"][1])
        events["truth"][0, 0, 4] ^= 1
        with self.assertRaises(AssertionError):
            score.evaluate(plan, events)

    def test_identifier_data_alignment(self):
        # Dummy descriptions only. Enumerate independent permutations.
        data = frozen.data
        messages = np.array([f"error-{i}" for i in range(56)]).reshape(28, 2)
        notes = np.array([f"act-{i}" for i in range(112)]).reshape(28, 2, 2)
        packed = data.pack(messages, notes)
        order, flip, two = data.orders()
        for row, i in enumerate(order):
            rec, a, b = packed["records"][packed["ids"][row]]
            s = notes.ravel()[i]
            self.assertEqual(packed["prompts"][row], data.query(s))
            self.assertEqual(rec, data.old.isolate(s))
            expected = messages[i // 4, :: 1 - 2 * flip[i]]
            self.assertEqual((a, b), tuple(map(data.old.isolate, expected)))
            j = 2 * i + flip[i]
            self.assertEqual(
                packed["table"][np.argsort(two)[j]], data.table(s, *expected)
            )
            self.assertEqual(
                packed["direct"][np.argsort(data.old.orders()[1])[j]],
                data.old.question(s, *expected),
            )
