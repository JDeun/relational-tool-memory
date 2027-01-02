"""Unrelated toy tensor and ledger fixtures for the complete FERRY flow."""

import contextlib
import hashlib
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
    import rtm_repair_memodaydory_ferry_calls as calls
    import rtm_repair_memodaydory_ferry_native as native
    import rtm_repair_memodaydory_ferry_policy as p
    import rtm_repair_memodaydory_ferry_worker as worker


def pair(u, change):
    return [[u, 0, 1], [u, 1, 1 - change]]


def sample(i):
    return {
        "old": [
            [pair(l * 5 + j, int(j < ((2 * i + l) % 6))) for j in range(5)]
            for l in range(2)
        ],
        "requests": [int(k < i % 7) for k in range(6)],
        "anchor": [99, 0, i % 2],
        "binding": [i % 2, i // 2 % 2],
    }


def bundle():
    rg = torch.Generator().manual_seed(4512)

    def rand(*shape):
        return torch.randn(*shape, generator=rg, dtype=torch.float64)

    n, d, f, t = 96, 4, 3, 7
    k = rand(n, 3, d)
    v = rand(n, 3, f)
    log = -rand(n).abs() / 20
    beta = rand(n, 3).sigmoid()
    state = rand(n, d, f)
    data = {
        "q": native._unit(rand(n, d)),
        "k": k,
        "v": v,
        "log_g": log,
        "beta": beta,
        "before": state,
        "after": native._step(state, native._unit(k), v, log, beta),
        "end_q": native._unit(rand(n, d)),
        "tail_k": native._unit(rand(n, t, 3, d)),
        "tail_v": rand(n, t, 3, f),
        "tail_log_g": -rand(n, t).abs() / 100,
        "tail_beta": rand(n, t, 3).sigmoid(),
        "stops": torch.ones(n, dtype=torch.long),
        "ends": torch.full((n,), t - 1, dtype=torch.long),
        "text": rand(n, 4, 5),
        "generalIdentity": torch.ones(8, dtype=torch.bool),
        "lengths": torch.full((n,), t, dtype=torch.long),
    }
    data["backward"] = native._tail(data, torch.arange(n), data["end_q"], reverse=True)
    return {k: x.numpy() for k, x in data.items()}


def seal(root, stem, other=None):
    names = [stem + ".npz", stem + ".json"] + ([other + ".json"] if other else [])
    with (root / (stem + ".sha256")).open("x") as stream:
        for name in names:
            digest = hashlib.sha256((root / name).read_bytes()).hexdigest()
            stream.write(f"{digest}  {name}\n")


@unittest.skipIf(torch is None, "requires torch")
class FerryPolicy(unittest.TestCase):
    def test_order(self):
        row = sample(0)
        targets = [{"ambiguous": 1, "outcomes": [1, 0]}]
        lane, y = p.labels([row], targets, train=False)
        self.assertEqual(p.digits(lane), "001111" * 2 + "110000" * 2)
        self.assertEqual(p.digits(y), "110000" * 2 + "001111" * 2)
        table = p.setup([row], torch.arange(6, dtype=p.D) / 10, train=False)
        self.assertEqual(table["index"].tolist(), list(range(6)) * 4)
        self.assertEqual(p.direction(table["binding"]).tolist(), [1] * 12 + [-1] * 12)
        self.assertEqual(p.counts(row, 0), p.counts(row, 1))

    def test_single_branch(self):
        t = p.setup([sample(0)], torch.linspace(0.13, 0.88, 6, dtype=p.D), train=False)
        bits = {}
        mixes = {}
        for j, arm in enumerate(p.CHOICE_ARMS):
            prob = torch.full((24,), float(j % 2), dtype=p.D)
            mixes["mix_" + arm] = prob.numpy()
            bits[arm] = (
                "0" * 24
                if arm == "fixed"
                else p.digits(p.choose_lane(prob, t["m"], 0.24))
            )
        seen = []

        def lookup(i, k):
            seen.append((i, k))
            return pair(10 + int(k), 0)

        result, _ = p.forecast(t, 0.24, mixes, bits, lookup)
        self.assertEqual(seen, [(0, k) for arm in p.CHOICE_ARMS for k in bits[arm]])
        self.assertEqual(set(result), set(p.ARMS))
        bits["internal"] = "1" * 24
        with self.assertRaises(ValueError):
            p.forecast(t, 0.24, mixes, bits, lookup)

    def test_full_mock(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            path = Path(tmp)
            rows = [sample(i) for i in range(128)]
            calls.emit(path, "history", {"train": rows, "validation": rows[::-1]})
            calls.emit(path, "prompts", [])
            worker.save(path, "capture", path, ["prompts.json"], bundle())
            seal(path, "capture")
            branches = [
                [pair(10, int(i % 3 == 0)), pair(11, i % 2)] for i in range(128)
            ]
            training = [
                {"outcomes": [int(i % 3 == 0) ^ (i % 2), 0], "ambiguous": i % 2}
                for i in range(128)
            ]
            calls.emit(path, "train", training)
            calls.emit(path, "branches", branches)
            worker.select(path, path)
            seal(path, "policy", "choices")
            calls.emit(
                path,
                "probes",
                [{"0": pair(10, 1), "1": pair(11, i % 2)} for i in range(128)],
            )
            worker.answer(path, path)
            seal(path, "forecast", "predictions")
            calls.emit(path, "targets", training[::-1])
            worker.replay(path, path)
            out = calls.grade_public(path)
            json.dumps(out, allow_nan=False)
            for entry in out["seeds"].values():
                stats = entry["stats"]
                self.assertTrue(stats["restored"] and stats["withdrawn"])
                self.assertEqual(stats["resetendChange"], 0)
                self.assertLess(stats["maxFoldReadError"], 1e-12)
                self.assertEqual(entry["scores"]["internal"]["nuisanceBitChanges"], 0)
                self.assertGreater(stats["changedFromEdited"], 0)
                self.assertEqual(
                    entry["scores"]["reset"]["bitDisagreementsInternal"],
                    entry["scores"]["uniform"]["bitDisagreementsInternal"],
                )
            with self.assertRaises(ValueError):
                worker.select(path, path)
