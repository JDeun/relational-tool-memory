"""Exercise the blind worker on a synthetic 52-layer model with tiny states."""

import unittest
from contextlib import nullcontext
from io import BytesIO
from unittest.mock import patch

import numpy as np

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_bridge_run as run
    import rtm_repair_memodaydory_suffix_phase as phase
    from rtm_repair_memodaydory_bridge_check import verify
    from test_repair_memodaydory_isolate_model import batch
    from test_repair_memodaydory_suffix_model import readers


@unittest.skipIf(torch is None, "requires torch")
class BlindRun(unittest.TestCase):
    def test_schedule(self):
        order = run.schedule()
        self.assertEqual(order.shape, (3, 8, 12))
        self.assertTrue((np.sort(order) == np.arange(12)).all())
        self.assertEqual(run.DIRECT, (0, 3, 4, 5, 7, 8, 10, 11))
        run.same(order, run.schedule(), "order")
        with self.assertRaises(ValueError):
            run.same(np.array([-0.0]), np.array([0.0]), "float")

    def test_all_controls_and_profiles(self):
        old, _, relation = readers(torch.float32, 43)
        net = run.Bridge(old.c, old.w)
        ids, loc = batch()
        theta = torch.linspace(-0.08, 0.12, 9)
        shared = torch.tensor([False, True, False, False])
        near = torch.tensor([False, False, True, False])
        flags = torch.tensor([True, False, True, False])
        numeric = torch.tensor([False, True, True, False])
        records = [("q1" if value else "q", "a", "b") for value in numeric]
        for obj, name, value in (
            (run.core, "YN", (1, 2)),
            (torch, "set_num_threads", lambda n: None),
            (run, "rss", lambda: 1),
            (run.equal, "match", lambda rec: shared),
            (run, "signal", lambda rec: flags),
            (run, "proximity", lambda rec: (near, None)),
            (run, "normalize", lambda q: q.rstrip("1")),
            (run, "retokenize", lambda *args: (ids, loc)),
            (run, "select", lambda *args: (ids, loc)),
            (run.brief, "augment", lambda *args: (ids, loc)),
            (phase, "_linux_sampler", lambda: nullcontext(lambda: (1, 2))),
        ):
            self.enterContext(patch.object(obj, name, value))
        self.enterContext(patch.dict(run.CAPTURES, h42=(8, 8), delta=(8, 8)))
        lengths = (loc[:, 0] + 1).numpy()
        meta = {
            "lengths": np.tile(lengths, (2, 1, 1)),
            "briefLengths": lengths[None],
            "signal": flags.numpy()[None],
            "numeric": numeric.numpy()[None],
            "shared": shared.numpy()[None],
            "near": near.numpy()[None],
        }

        def launch(j, profile=False):
            f = BytesIO()
            run.measure(
                net, ids, loc, None, j, relation, theta, f, None, records, profile
            )
            f.seek(0)
            with np.load(f, allow_pickle=False) as archive:
                row = dict(archive)
            run.validate(row, meta, 0, j, profile)
            return row

        rows = [launch(j) for j in range(len(run.ARMS))]
        for j in run.PROFILE:
            row = launch(j, True)
            for k in run.CAPTURES if j else ("final", "bits", "tail"):
                run.same(row[k], rows[j][k], k)
            self.assertEqual(row["phase"].shape, (7, 4))
            self.assertEqual(row["phase"][0].tolist(), [8, 0, 1, 2])
        actual = {
            k: np.repeat(np.stack([r[k] for r in rows[:10]])[:, None], 8, axis=1)
            for k in run.CAPTURES
        }
        self.assertTrue(verify(actual, relation.numpy(), theta.numpy())["verified"])
        base = rows[0]["tail"]
        direct = base.copy()
        direct[:2] += 0.4
        grouped = direct.reshape(-1, 2).copy()
        grouped[1:3] = grouped[1:3].mean(1, keepdims=True)
        run.same(rows[10]["final"], direct, "category")
        run.same(rows[11]["final"], grouped.ravel(), "near")
        run.same(rows[11]["tail"], base, "unchanged")
        meta["near"][:] = False
        with self.assertRaises(ValueError):
            run.validate(rows[11], meta, 0, 11, False)
