"""Toy ledgers and random tensors. No query to either QUAY data split."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_quay_calls as calls
    import rtm_repair_memodaydory_quay_policy as p
    import rtm_repair_memodaydory_quay_worker as worker
    from test_repair_memodaydory_ferry_policy import pair, sample, seal
    from test_repair_memodaydory_quay_native import bundle


def example(i):
    row = sample(i)
    del row["binding"]
    n = i % 4
    row["links"] = [[j % 2, (j % 2) ^ int(j < n)] for j in range(3)]
    return row


@unittest.skipIf(torch is None, "requires torch")
class QuayTests(unittest.TestCase):
    def test_vectors(self):
        table = p.setup(
            [example(i) for i in range(17)], torch.arange(6, dtype=p.D) / 7, train=False
        )
        self.assertEqual(table["index"][-14:].tolist(), list(range(14, 28)))
        self.assertEqual(table["votes"][:56].tolist(), [0] * 28 + [3] * 28)
        self.assertEqual(table["votes"][56:112].tolist(), [1] * 28 + [2] * 28)
        self.assertEqual(table["prior"][0], 1 / 8)
        self.assertEqual(p.categories(14).tolist(), [0, 0, 1, 1] * 3 + [2, 2])
        with self.assertRaises(ValueError):
            p.votes({"links": [[1, 0]]})

    def test_calibration(self):
        train = [{"outcomes": [0, 1], "orientation": t} for t in (0, 1, 0, 1)]
        _, _, theta = p.fit_law(
            [example(i) for i in range(4)], [[pair(10, 0), pair(11, 0)]] * 4, train
        )
        self.assertEqual(theta.tolist(), [0.25, 0.75, 0.25, 0.75])
        self.assertTrue(
            torch.equal(
                p.signal(theta, 2)[:, 0],
                torch.tensor([0.5, -0.5, 0.5, -0.5] * 2, dtype=p.D),
            )
        )

    def test_budget(self):
        t = p.setup(
            [example(0)],
            torch.tensor([0.2, 0.3, 0.4, 0.6, 0.7, 0.8], dtype=p.D),
            train=False,
        )
        internal = torch.full((56,), 0.5, dtype=p.D)
        mixes = {"mix_" + arm: internal.numpy() for arm in p.CHOICE_ARMS}
        choice = p.old.digits(p.old.choose_lane(internal, t["m"], 0.2))
        bits = {k: choice if k != "fixed" else "0" * 56 for k in p.CHOICE_ARMS}
        seen = []

        def lookup(i, k):
            seen.append((i, k))
            return pair(10 + int(k), 0)

        p.forecast(t, 0.2, mixes, bits, lookup)
        self.assertEqual(seen, [(0, k) for arm in p.CHOICE_ARMS for k in bits[arm]])
        bits["internal"] = "1" if choice[0] == "0" else "0"
        with self.assertRaises(ValueError):
            p.forecast(t, 0.2, mixes, bits, lookup)

    def test_sealed_flow(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            root = Path(tmp)
            rows = [example(i) for i in range(128)]
            calls.emit(root, "history", {"train": rows, "validation": rows[::-1]})
            calls.emit(root, "prompts", [])
            worker.save(root, "capture", root, ["prompts.json"], bundle())
            seal(root, "capture")
            train = [
                {
                    "outcomes": [int(i % 3 == 0) ^ (i % 2), 0],
                    "orientation": int(i % 4 >= 2) ^ int(i % 9 == 0),
                    "ambiguous": i % 2,
                }
                for i in range(128)
            ]
            calls.emit(root, "train", train)
            calls.emit(
                root,
                "branches",
                [[pair(10, int(i % 3 == 0)), pair(11, i % 2)] for i in range(128)],
            )
            worker.select(root, root)
            seal(root, "policy", "choices")
            visits = calls.visits(calls.read(root, "choices"), 128)
            calls.emit(
                root,
                "probes",
                [
                    {k: pair(10 + int(k), int(k) ^ (i % 2)) for k in sorted(v)}
                    for i, v in enumerate(visits)
                ],
            )
            worker.answer(root, root)
            seal(root, "forecast", "predictions")
            calls.emit(root, "targets", train[::-1])
            worker.replay(root, root)
            result = calls.grade_public(root)
            json.dumps(result, allow_nan=False)
            self.assertFalse(result["strictAccuracy"])
            for entry in result["seeds"].values():
                s = entry["stats"]
                self.assertTrue(s["restored"] and s["withdrawn"] and s["foldExact"])
                self.assertGreater(s["editedContextChanges"], 0)
                self.assertGreater(s["internalManyTokens"], s["lateManyTokens"])
                self.assertEqual(entry["scores"]["internal"]["nuisanceBitChanges"], 0)
                self.assertEqual(
                    entry["scores"]["folded"]["bitDisagreementsInternal"], 0
                )
            with self.assertRaises(ValueError):
                worker.select(root, root)
