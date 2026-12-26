"""Synthetic checks for R5657. No archives or pretrained weights are loaded."""

import contextlib
import copy
import io
import json
import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_writer as writer
import rtm_carry_online_budget_confirmation_source_writer_audit as audit
import torch


class Fake:
    def features(self, z, kind):
        a, b = z.unbind(-1)
        return torch.cat((a * b, a + b if kind == "hidden" else a - b), dim=1)


def synthetic():
    live = {
        "ordinary": [6, 0],
        "backbone": "qwen",
        "revision": "synthetic",
        "legacy": 0.0,
        "gradient": {
            key: {
                "norm": [1, 2],
                "relative": 0.0,
                "autograd": np.eye(2).tolist(),
                "finite": np.eye(2).tolist(),
            }
            for key in audit.KINDS
        },
    }
    for scale in ("Raw", "Normalized"):
        live["cache" + scale] = dict.fromkeys(audit.KINDS, 0.0)
        live["full" + scale] = dict.fromkeys(audit.KINDS[:2], 0.0)
        live["off" + scale] = dict.fromkeys(("experienceOff", "relationOff"), 0.0)
    doc = {
        "run": 5655,
        "registration": writer.REG,
        "backbone": "qwen",
        "arms": list(writer.core.NAMES),
        "sources": ["synthetic-weights", "layout", "counts", "teacher"],
        "fields": list(writer.trainer.FIELDS),
        "lengths": list(writer.replay.LENGTHS),
        "correction": [],
        "live": live,
        "training": {
            "steps": 96,
            "batch": 32,
            "lr": 0.001,
            "clip": 1,
            "timingPenalty": 0.1,
            "ridge": 1e-6,
        },
    }
    start = {"raw": doc["sources"][0], "live": {"revision": live["revision"]}}
    v = {
        k: np.array(doc[k])
        for k in ("run", "registration", "sources", "fields", "lengths")
    }
    grid = writer.replay.grid()
    v.update(name=np.array("qwen"), names=np.array(doc["arms"]), grid=grid.numpy())
    weights = {"name": v["name"], "names": v["names"], "run": np.array(5632)}
    rng = np.random.default_rng(39873)
    counts = rng.multinomial(3072, np.full(len(grid), 1 / len(grid)), size=3)
    targets = rng.uniform(0.2, 0.8, counts.shape)
    fake = Fake()
    for i in range(3):
        states, theta = [], []
        for kind in writer.core.TRAIN:
            initial = [x.detach() for x in writer.core.init(10 + i)]
            for j, x in enumerate(initial):
                weights[f"param_{i}_{kind}_{j}"] = x.numpy()
            state, _ = writer.replay.catalog(fake, initial, kind, grid)
            states.append(state.numpy())
            theta.append(writer.readout.fit(states[-1], counts[i], targets[i]))
        with contextlib.redirect_stdout(io.StringIO()):
            raw, record, _, _ = writer.fit_seed(
                fake, "qwen", grid, weights, states, counts[i], targets[i], theta, i
            )
        v.update(raw)
        doc["correction"].append(record)
    return doc, v, start, weights, counts, targets


class TestWriterAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        old = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            cls.args = synthetic()
        finally:
            torch.set_num_threads(old)

    def setUp(self):
        self.inputs = copy.deepcopy(self.args)
        self.doc, self.v, self.start, self.weights, self.counts, self.targets = (
            self.inputs
        )

    def rejects(self):
        with self.assertRaises((ValueError, AssertionError)):
            audit.verify(*self.inputs)

    def test_complete_archive_and_support(self):
        result = audit.verify(*self.inputs)
        json.dumps(result, allow_nan=False)
        self.assertEqual(len(result["hiddenWriteNorms"]), 3)
        for key in ("predictionMax", "refitMax", "controlMax", "replayMax"):
            self.assertLess(result[key], 1e-11)
        self.targets[self.counts == 0] = np.nan
        self.assertEqual(result, audit.verify(*self.inputs))
        self.targets[self.counts > 0] = 0.2
        self.rejects()

    def test_post_refit_and_pre_refit_cut_reset(self):
        for field in ("before_1", "predictions_1"):
            for j in (0, 4, 5):
                self.v[field][j, 760, 0] += 1e-5
                self.rejects()
                self.v[field][j, 760, 0] -= 1e-5

    def test_corrupt_must_match_inverted_count_even_with_consistent_head(self):
        base = "audit_0_"
        self.v[base + "corruptStates"][:, 2] = self.v[base + "cleanStates"][:, 2]
        self.v[base + "corrupt"][2] = self.v[base + "clean"][2]
        self.doc["correction"][0]["changed"] = float(
            abs(self.v[base + "corrupt"] - self.v[base + "clean"]).max()
        )
        self.rejects()

    def test_retraction_and_early_restore(self):
        for field in ("retract", "restore"):
            a = self.v[f"audit_1_{field}States"]
            a[1, 7, 1] += 1e-3
            self.rejects()
            a[1, 7, 1] -= 1e-3

    def test_fields_order_loss_and_gradient(self):
        self.v["fields"][0] = "other"
        self.rejects()
        self.v["fields"][0] = "risk"
        self.v["order_0"] = self.v["order_0"][::-1]
        self.rejects()
        self.v["order_0"] = self.v["order_0"][::-1]
        self.v["loss_0_preMLP"][1, 2] += 0.02
        self.rejects()
        self.v["loss_0_preMLP"][1, 2] -= 0.02
        self.doc["live"]["gradient"]["preMLP"]["finite"][0][1] = 1e-4
        self.rejects()

    def test_disconnected_off_and_frozen_timing(self):
        self.weights["param_0_off_0"][0, 1, 4] += 1e-6
        self.rejects()
        self.weights["param_0_off_0"] = self.v["param_0_off_0"].copy()
        self.weights["param_0_direct_3"][4, 1] += 1e-6
        self.rejects()

    def test_hidden_writers_and_live_errors(self):
        self.weights["param_0_hidden_0"][0] = self.v["param_0_hidden_0"][0]
        self.rejects()
        self.weights["param_0_hidden_0"] = self.args[3]["param_0_hidden_0"]
        self.doc["live"]["ordinary"] = [6, 1]
        self.rejects()
        self.doc["live"]["ordinary"] = [6, 0]
        self.doc["live"]["fullNormalized"]["hidden"] = np.nan
        self.rejects()


if __name__ == "__main__":
    unittest.main()
