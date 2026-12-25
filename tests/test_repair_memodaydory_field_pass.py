"""Exercise the frozen worker, all paths and post-seal accounting on synthetic rows."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_core as core
    import rtm_repair_memodaydory_field_pass as run
    import rtm_repair_memodaydory_field_score as score
    from rtm_repair_memodaydory_head_toy import fixture
    from rtm_repair_memodaydory_site_model import Sites
    from test_repair_memodaydory_field_forward import params


@unittest.skipIf(torch is None, "requires torch")
class PassTests(unittest.TestCase):
    def test_fold_and_resource_order(self):
        rng = np.random.default_rng(88731)
        layout = rng.permutation(32).reshape(8, 4)
        rows = score.prior.row_order(layout)
        z = {
            k: rng.normal(size=(8, 8))
            for k in ("base", "later", "unary", "joint", "scalar", "virtual")
        }
        z.update(rows=rows, effective=rng.random((8, 8)) > 0.5)
        direct = score.controls(z, layout)
        self.assertEqual(len(direct), 6)
        np.testing.assert_array_equal(direct["unmodified"].ravel()[rows], z["base"] > 0)
        self.assertEqual(len(set(run.paths())), 129)
        self.assertEqual(next(run.paths()), ("warm", 0, 0, 0))
        for order in run.order():
            self.assertEqual(sorted(order), list(range(16)))

    def test_aggregate(self):
        temp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        meta = {
            "lengths": np.full((2, 8, 8), 3, np.int64),
            "briefLengths": np.full((8, 8), 2, np.int64),
        }
        for name, p, b, a in run.paths():
            row = {
                k: np.zeros(shape, dtype=dtype)
                for k, (dtype, shape) in run.spec(5).items()
            }
            row["lengths"].fill(3)
            row["briefLengths"].fill(2)
            row["ns"].fill(100 * p + 10 * a + b + 1)
            row["baseline"].fill(1)
            row["peak"].fill(2)
            run.bridge._save(temp / (name + ".npz"), row, row)
        out = run.aggregate(temp, meta, width=5)
        self.assertEqual(out["ns"][1, 4, 2], 143)
        self.assertEqual(out["exit"].shape, (2, 8, 8, 8, 5))
        self.assertEqual(out["pending"].dtype, np.bool_)
        self.assertEqual(set(out), set(run.spec(5)) | {"order"})

    def test_end_to_end_one_batch(self):
        self.enterContext(patch.object(core, "YN", (1, 2)))
        cfg, w, ids, loc, _ = fixture(torch.float32, 79411)
        net = run.Field(cfg, w, chunk=2)
        ref = Sites(cfg, w, chunk=2)
        plan = run.PLANS[0]
        params_one = params(79413)
        margin, saved = ref.sites(ids, loc, plan)
        states = np.zeros((8, 52, 8, 8), np.float32)
        for j, values in saved.items():
            states[:, j] = values.numpy()
        arms = [run.forward(net, ids, loc, plan, params_one, a) for a in run.ARMS]
        raw = {
            k: np.repeat(np.stack([item[k] for item in arms])[:, None], 8, axis=1)
            for k in arms[0]
        }
        trained = {k: np.repeat(v[None], 8, axis=0) for k, v in params_one.items()}
        tail = np.repeat(margin.numpy()[None], 8, axis=0)
        check = score.verify(raw, trained, states, tail, plan)
        self.assertTrue(check["passed"], check)
        diag = score.details(raw, tail > 0, np.arange(32).reshape(8, 4))
        json.dumps(diag, allow_nan=False)
        self.assertEqual(diag["ko"]["rows"], 32)
        self.assertEqual(
            diag["bothWeak"]["rows"]
            + diag["onlyWeak"]["rows"]
            + diag["strong"]["rows"],
            64,
        )
