import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_pintail_fit as f
import torch


def hand():
    rows = [0, 1, 2, 3]
    train = {"parts": [[i % 2, i // 2, 0, 1] for i in rows]}
    base = np.arange(8 * 2 * 3 * 4, dtype=float).reshape(8, 2, 3, 4) % 7
    mask = np.zeros((8, 3, 7), dtype=bool)
    mask[:, 0, :2] = True
    mask[:, 1, 2:5] = True
    mask[:, 2, 5:] = True
    unknown = np.zeros((8, 3), dtype=bool)
    unknown[4, 2] = True
    cache = {
        "tri": np.arange(8 * 3 * 5, dtype=np.int32).reshape(8, 3, 5) % 7 + 1,
        "triple": base[:, 0],
        "lowrank": np.tile(base[:, 0], (1, 1, 3)),
        "native": base,
        "plain1": base[:, 1],
        "mlp": base + 1,
        "position": base[:, 0],
        "lexical": np.arange(8 * 3 * 5, dtype=np.int32).reshape(8, 3, 5) % 6 + 1,
        "written": base + 3,
        "fields": np.arange(4 * 8 * 3 * 4, dtype=float).reshape(4, 8, 3, 4) % 5,
        "fieldMask": mask,
        "unknown": unknown,
    }
    return cache, train, rows


class Fits(unittest.TestCase):
    def test_project(self):
        x = torch.arange(1, 10, dtype=torch.double)
        # [1,2,3] * [6,4,5] * [8,9,7]
        self.assertEqual(f.project(x).tolist(), [48, 72, 105])
        other = x.reshape(3, 3).flip(0).flatten()
        self.assertFalse(torch.equal(f.project(x), f.project(other)))
        self.assertTrue(
            torch.equal(f.project(torch.stack((x, other)))[0], f.project(x))
        )

    def test_signed_blocks(self):
        x = torch.ones(3 * 33, dtype=torch.float32)
        y = f.project(x)
        self.assertEqual(y.shape, (32,))
        self.assertEqual(y[:4].tolist(), [0, 2, 2, 1])
        with self.assertRaises(ValueError):
            f.project(x[:-1])

    def test_controls_and_independence(self):
        torch.set_num_threads(1)
        cache, train, ids = hand()
        data, arrays, held, native, written = f.compile_heads(cache, train, ids)
        self.assertEqual(data["lengths"][0], [2, 3])
        self.assertEqual(data["unknown"][0], [False, False, True])
        self.assertFalse(any(held["unknown"][0]))
        self.assertEqual(np.shape(data["mlp"]), (4, 2, 4))
        self.assertEqual(np.shape(data["l1"]), (4, 4))
        h = torch.from_numpy(cache["fields"])
        self.assertEqual(data["off0"], written(h[1, 4:, None].expand(-1, 2, -1, -1)))
        self.assertEqual(data["removed"], native(h[2, 4:, None].expand(-1, 2, -1, -1)))
        cache["lowrank"][4:] = 0
        _, second, other, _, _ = f.compile_heads(cache, train, ids)
        for method in ("lowrank", "project"):
            self.assertEqual(other[method], held[method])
            for field in ("Cmd", "End"):
                for bank in ("basis", "w", "scale", "outerScale"):
                    k = bank + "_" + method + field
                    self.assertTrue(np.array_equal(arrays[k], second[k]))

    def test_replay_dispatch(self):
        # A minimal deterministic policy isolates live mode-to-role remapping.
        roles = np.zeros((2, 2, 15), dtype=np.int64)
        roles[:, 1, 0] = 1
        old = np.array([[[0.0], [1.0]]])
        new = np.array([[[1.0], [1.0]]])
        cache = {
            "info": roles,
            "nonzero": np.ones((1, 2), dtype=bool),
            "cost": np.array([[4, 4], [4, 4]]),
            "edited": np.array([[True, False]]),
            "writtenNew": new,
            "writtenUndo": old,
            "writtenAgain": new,
            "editNew": 1 - new,
            "editUndo": 1 - old,
            "editAgain": 1 - new,
        }
        data = {
            "written": old.tolist(),
            "native": (1 - old).tolist(),
            "removed": old.tolist(),
            "off0": (1 - old).tolist(),
        }

        def reader(x):
            return x.tolist()

        def decide(values, role, kind, cal):
            key = {"internal": "written", "fold": "written", "full": "native"}.get(
                kind, kind
            )
            v = int(values[key][role][0])
            return (
                {"action": [0, 0], "bits": [[v, v]] * 2, "route": [[1 + role] * 2] * 2},
                [v],
                [[[0] * 5] * 2] * 2,
            )

        modules = {
            "rtm_repair_memodaydory_pintail_policy": SimpleNamespace(
                compile_one=decide, calibration=lambda a, b: (0.5,)
            ),
            "rtm_repair_memodaydory_pintail_grade": SimpleNamespace(
                ARMS=("internal", "fold", "full", "removed", "off0")
            ),
        }
        heads = (data, {}, {"tri": [[0, 1, 0, 1]]}, reader, reader)
        train = {"forced": [[0, 1]], "observed": [[0, 1]], "parts": [[0, 1, 0, 1]]}
        with (
            patch.dict(sys.modules, modules),
            patch.object(f, "compile_heads", return_value=heads),
            patch.object(f, "laws", return_value=[[None, None]]),
            patch.object(f, "context", side_effect=lambda law, source, sign: source),
        ):
            _, out, proof = f.fit(cache, train, [{"tools": [0]}] * 2)
        self.assertEqual(out["chosen_internal"].shape, (1, 2, 2, 2, 5))
        self.assertEqual(out["editNew"][0, 0, 0], 1)
        self.assertEqual(out["revised_full_bits"][0, 0, 0, 0], 0)
        self.assertEqual(out["revised_off0_bits"][0, 0, 0, 0], 0)
        self.assertEqual(out["revised_removed_bits"][0, 0, 0, 0], 1)
        for key in (
            "otherRead",
            "restoredRead",
            "reappliedRead",
            "foldAgreement",
            "decisionsMove",
        ):
            self.assertTrue(proof[key])
