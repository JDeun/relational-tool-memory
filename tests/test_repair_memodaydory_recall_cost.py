"""Synthetic repeated measurements for the independent Recall audit."""

import unittest
from copy import deepcopy

import numpy as np
from rtm_repair_memodaydory_recall_cost import verify


class RecallCost(unittest.TestCase):
    def setUp(self):
        layout = np.arange(32, dtype=np.int64).reshape(4, 8).T.copy()
        yes = np.broadcast_to([True, False], (8, 4, 2)).copy()
        scores = np.zeros((10, 8, 4, 2), dtype=np.float32)
        scores[:, :, :, 0] = 1.0
        # Two missed positive endpoints per arm, from different situations
        # within the same batch. Zero margins on all negative endpoints.
        scores[:, 0, :2, 0] = 0.0
        scores[2, 0, :2, 0] = 1.0
        scores[9, :, :, 0] = -1.0
        scores[9, :, :, 1] = 1.0
        jitter = np.array([3, 21, 0, 11, 1, 5, 2, 8], dtype=np.int64)
        ns = np.full((3, 10, 8), 200, dtype=np.int64) + jitter
        ns[:, 2] -= 100
        ns[:, 1] -= 150
        ns[2, 0, 0] += 1
        peak = np.full_like(ns, 700) + jitter
        peak[:, 2] -= 100
        peak[:, 1] -= 150
        baseline = np.full_like(ns, 350)
        baseline[:, :, 0] -= 100
        self.raw = {"scores": scores, "ns": ns, "peak": peak, "baseline": baseline}
        self.layout, self.yes = layout, yes

    def expected(self, best=3, **changes):
        raw = self.raw
        hits = ((raw["scores"] > 0) == self.yes).sum((1, 2, 3)).tolist()
        ns = raw["ns"]
        seconds = ns.sum(2) / 1e9
        peak = raw["peak"].max(2)
        extra = (raw["peak"] - raw["baseline"]).max(2)
        gates = {
            "accuracy": True,
            "robust": True,
            "time": True,
            "peak": True,
            "extra": True,
        }
        gates.update(changes)
        return dict(
            hits=hits,
            bestDirect=best,
            totalNs=ns.sum(2).tolist(),
            peakBytes=peak.tolist(),
            extraBytes=extra.tolist(),
            seconds=seconds.tolist(),
            perCorrect=[
                [float(t / n) if n else None for t, n in zip(row, hits, strict=True)]
                for row in seconds
            ],
            medianSeconds=np.median(ns / 1e9, axis=2).tolist(),
            p95Seconds=np.quantile(ns / 1e9, 0.95, axis=2).tolist(),
            peakMiB=(peak / 2**20).tolist(),
            extraMiB=(extra / 2**20).tolist(),
            **gates,
            superior=all(gates.values()),
        )

    def validate(self, saved):
        return verify(self.raw, self.yes, self.layout, saved)

    def test_strict_gates_and_tiebreak(self):
        self.assertTrue(self.validate(self.expected()))
        self.raw["ns"][2, 0, 0] -= 1
        self.assertTrue(self.validate(self.expected(best=0)))
        self.raw["scores"][0, 3, 0, 0] = 0
        self.assertTrue(self.validate(self.expected()))
        self.raw["scores"][6] = self.raw["scores"][2]
        self.assertTrue(self.validate(self.expected(accuracy=False)))

    def test_dropping_one_situation_is_not_dropping_one_batch(self):
        self.layout = np.arange(32, dtype=np.int64).reshape(8, 4)
        self.assertTrue(self.validate(self.expected(robust=False)))

    def test_one_tied_repeat_fails_even_if_aggregates_win(self):
        pristine = deepcopy(self.raw)
        for gate in ("time", "peak", "extra"):
            with self.subTest(gate=gate):
                self.raw = deepcopy(pristine)
                if gate == "time":
                    self.raw["ns"][1, 8] = self.raw["ns"][1, 2]
                    self.raw["scores"][8, 1, 0, 0] = 0.0
                elif gate == "peak":
                    self.raw["peak"][0, 7] -= 100
                    self.raw["baseline"][0, 7] -= 100
                else:
                    self.raw["baseline"][2, 4] += 100
                self.assertTrue(self.validate(self.expected(**{gate: False})))

    def test_reject_every_saved_field(self):
        for name in self.expected():
            saved = self.expected()
            value = saved[name]
            if isinstance(value, bool):
                saved[name] = not value
            elif name == "bestDirect":
                saved[name] = 4
            elif name == "hits":
                saved[name][-1] += 1
            else:
                saved[name][2][8] += 1
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.validate(saved)
        saved = self.expected()
        saved["perCorrect"][1][-1] = 0.0
        with self.assertRaises(ValueError):
            self.validate(saved)

    def test_reject_malformed(self):
        saved = self.expected()
        pristine = deepcopy(self.raw)
        for key, value in (
            ("ns", self.raw["ns"][:2]),
            ("peak", self.raw["peak"].astype(np.float64)),
            ("scores", np.full_like(self.raw["scores"], np.nan)),
        ):
            self.raw = dict(pristine)
            self.raw[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.validate(saved)
        self.raw = pristine
        self.layout[0, 0] = self.layout[1, 0]
        with self.assertRaises(ValueError):
            self.validate(saved)
