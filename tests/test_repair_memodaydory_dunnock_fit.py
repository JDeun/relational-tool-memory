import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_dunnock_fit as f


def hand():
    rows = [0, 1, 2, 3]
    train = {"parts": [[i % 2, i // 2, 0, 1] for i in rows]}
    base = np.arange(12 * 2 * 3 * 4, dtype=float).reshape(12, 2, 3, 4) % 7
    mask = np.zeros((12, 3, 7), dtype=bool)
    mask[:, 0, :2] = True
    mask[:, 1, 2:5] = True
    mask[:, 2, 5:] = True
    unknown = np.zeros((12, 3), dtype=bool)
    unknown[4, 2] = True
    cache = {
        "tri": np.arange(12 * 3 * 5, dtype=np.int32).reshape(12, 3, 5) % 7 + 1,
        "triple": base[:, 0],
        "lowrank": np.tile(base[:, 0], (1, 1, 3)),
        "native": base,
        "plain1": base[:, 1],
        "mlp": base + 1,
        "position": base[:, 0],
        "lexical": np.arange(12 * 3 * 5, dtype=np.int32).reshape(12, 3, 5) % 6 + 1,
        "written": base + 3,
        "fields": np.arange(4 * 12 * 3 * 4, dtype=float).reshape(4, 12, 3, 4) % 5,
        "fieldMask": mask,
        "unknown": unknown,
    }
    cache.update(
        folded=base.copy(),
        frozen=base * 0.7,
        late=base * 0.2,
        residual=base + 0.25,
        isolated=base[:, 0, 2].copy(),
        isolatedLengths=np.full(12, 3),
        isolatedIndex=np.arange(12),
        foldError=np.zeros((12, 2, 3, 2)),
    )
    cache["unwritten"] = cache["fields"][1].copy()
    return cache, train, rows


class Fits(unittest.TestCase):
    def test_mixed_order(self):
        mask = hand()[0]["fieldMask"].copy()
        mask[1, :2] = mask[1, 1::-1].copy()
        self.assertEqual(f.first_index(mask)[:2], [0, 1])
        mask[0, 0, 6] = True
        with self.assertRaises(ValueError):
            f.first_index(mask)

    def test_full_hand(self):
        import rtm_repair_memodaydory_dunnock_grade as g

        cache, train, ids = hand()
        roles = np.zeros((12, 2, 15), dtype=np.int64)
        roles[:, 1, 0] = 1
        cache.update(
            info=roles,
            nonzero=np.ones((8, 2), dtype=bool),
            edited=np.ones((8, 2), dtype=bool),
            cost=np.full((12, 2), 7),
        )
        for key, src in (("edit", "native"), ("written", "written")):
            cache[key + "Undo"] = cache[src][4:].copy()
            cache[key + "New"] = cache[key + "Again"] = cache[src][4:, ::-1].copy()
        train["forced"] = train["observed"] = [[0, 1]] * 4
        with patch.object(
            f, "laws", return_value=[[(0.25, (0.125, 0.875), (0.125, 0.875))] * 2] * 8
        ):
            pred, raw, proof = f.fit(
                cache, train, [{"tools": ids}, {"tools": list(range(8))}]
            )
        self.assertEqual(set(pred), set(g.ARMS))
        self.assertEqual(raw["chosen_full"].shape, (8, 2, 2, 2, 7))
        for name in (
            "otherRead",
            "restoredRead",
            "reappliedRead",
            "foldAgreement",
            "foldIntegrated",
            "foldFeatures",
            "uncutAgreement",
            "calibrated",
        ):
            self.assertTrue(proof[name], name)
        self.assertEqual(pred["finish"]["bits"], pred["uncut"]["bits"])
        for key in set(pred) - set(g.POLICIES):
            self.assertEqual(pred["finish"]["action"], pred[key]["action"])
