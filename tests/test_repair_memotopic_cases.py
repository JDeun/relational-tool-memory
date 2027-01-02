"""Synthetic descriptions with public-only duplicate checks and real R436 execution."""

import unittest
from itertools import product

import numpy as np
from rtm_repair_memotopic_cases import build


def synthetic_pairs():
    return tuple(
        tuple(
            tuple(
                (f"service {site}-{i}-{s}", f"request {site}-{i}-{s}") for s in range(2)
            )
            for i in range(32)
        )
        for site in range(2)
    )


class TestTopicCases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pairs = synthetic_pairs()
        cls.d = build(9123, pairs=cls.pairs)

    def test_layout_and_balance(self):
        d = self.d
        fields = {
            "site": (),
            "transport": (),
            "preferred": (),
            "group": (),
            "language": (),
            "cards": (2,),
            "query": (),
            "keys": (8,),
            "match": (),
            "mode": (),
            "target": (2,),
            "allowed": (2, 8),
        }
        self.assertEqual(fields.keys(), d.keys())
        for field, shape in fields.items():
            self.assertEqual(d[field].shape, (512, *shape))
        self.assertEqual(d["allowed"].dtype.kind, "b")
        self.assertEqual(d["keys"].dtype.kind, "i")
        self.assertTrue(np.isin(d["keys"], [0, 1]).all())
        np.testing.assert_array_equal(d["site"], np.repeat(["north", "south"], 256))
        np.testing.assert_array_equal(
            d["language"], np.tile(np.repeat(["en", "ko"], 128), 2)
        )
        np.testing.assert_array_equal(d["group"], np.repeat(np.arange(64), 8))
        for start in range(0, 512, 128):
            axes = []
            for i in range(start, start + 128, 8):
                old, now = d["keys"][i, 4:6]
                axes.append(
                    (
                        int(d["preferred"][i] == "slate"),
                        int(d["transport"][i] == "mcp"),
                        d["mode"][i],
                        old ^ now,
                    )
                )
            self.assertEqual(sorted(axes), list(product((0, 1), repeat=4)))

    def test_card_identity_and_no_hidden_input(self):
        d = self.d
        for i in range(0, 512, 8):
            provider = self.pairs[i // 256][(i // 8) % 32]
            for j, (task, order, q) in enumerate(product((0, 1), repeat=3), i):
                selected = d["match"][j]
                self.assertEqual(selected, order ^ q)
                self.assertEqual(d["cards"][j, selected], provider[q][0])
                self.assertEqual(d["query"][j], provider[q][1])
                keys = d["keys"][j]
                np.testing.assert_array_equal(
                    keys[4:], np.roll(d["keys"][i, 4:], 2 * order)
                )
                self.assertEqual(keys[0], d["keys"][i, 0])
                self.assertEqual(keys[3], int(d["preferred"][j] == "slate"))
                self.assertEqual(keys[4] ^ keys[5] ^ keys[6] ^ keys[7], 1)
                flag = keys[4 + 2 * selected] ^ keys[5 + 2 * selected]
                self.assertEqual(
                    d["mode"][j], 2 + (keys[0] ^ flag) if task else d["mode"][i]
                )
        # Switching the request changes only the question and scoring fields.
        for key in ("cards", "keys", "preferred", "transport", "group"):
            np.testing.assert_array_equal(d[key][::2], d[key][1::2])
        np.testing.assert_array_equal(d["target"][0::8], d["target"][1::8])
        np.testing.assert_array_equal(d["mode"][4::8] + d["mode"][5::8], np.full(64, 5))

    def test_permissions_and_target(self):
        d = self.d
        for i, mode in enumerate(d["mode"]):
            pref = int(d["preferred"][i] == "slate")
            limits = np.array([(8, 4), (4, 8), (6, 8), (7, 8)])[mode]
            expected = np.arange(1, 9) <= limits[:, None]
            np.testing.assert_array_equal(d["allowed"][i, [pref, 1 - pref]], expected)
            np.testing.assert_array_equal(
                d["keys"][i, 1:3], (expected[1, 7], expected[0, 5])
            )
            self.assertEqual(
                tuple(d["target"][i]), (1 - pref, 8) if mode == 1 else (pref, limits[0])
            )

    def test_seed_replay(self):
        again = build(9123, pairs=self.pairs)
        for key in self.d:
            np.testing.assert_array_equal(self.d[key], again[key])
        self.assertFalse(
            np.array_equal(self.d["keys"], build(9124, pairs=self.pairs)["keys"])
        )


if __name__ == "__main__":
    unittest.main()
