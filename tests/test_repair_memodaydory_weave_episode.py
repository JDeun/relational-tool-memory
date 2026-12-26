"""Synthetic checks of query isolation and correction by actual setting."""

import unittest
from itertools import product

import torch
from rtm_repair_memodaydory_weave_episode import build


class WeaveEpisodeTest(unittest.TestCase):
    def setUp(self):
        self.z = torch.arange(192 * 12, dtype=torch.float64).reshape(8, 6, 2, 2, 12)
        self.y = torch.arange(96).reshape(8, 6, 2) % 3 == 1
        self.ids = torch.tensor(
            [[x for x in range(8) if x != t and x != 7 - t] for t in range(8)],
            dtype=torch.int64,
        )

    def test_all_rows_against_independent_loop(self):
        z = self.z.transpose(2, 3)
        out = build(z, self.y, self.ids)
        sizes = {
            "x": (192, 12),
            "keys": (192, 5, 12),
            "opposite": (192, 5, 12),
            "bits": (192, 5, 3),
            "signs": (192, 5, 2),
        }
        self.assertEqual(set(out), set(sizes))
        for k, expected in sizes.items():
            self.assertEqual(out[k].dtype, torch.float64)
            self.assertEqual(tuple(out[k].shape), expected)
        for i, (t, c, lang, s) in enumerate(
            product(range(8), range(6), range(2), range(2))
        ):
            self.assertTrue(torch.equal(out["x"][i], z[t, c, lang, s]))
            original = f"{int(self.ids[t, c]):03b}"
            for j, k in enumerate(k for k in range(6) if k != c):
                self.assertTrue(torch.equal(out["keys"][i, j], z[t, k, lang, s]))
                self.assertTrue(
                    torch.equal(out["opposite"][i, j], z[t, k, lang, 1 - s])
                )
                other = f"{int(self.ids[t, k]):03b}"
                bits = [
                    1 if a == b else -1 for a, b in zip(original, other, strict=True)
                ]
                self.assertEqual(out["bits"][i, j].tolist(), bits)
                self.assertEqual(
                    out["signs"][i, j].tolist(),
                    [1 if self.y[t, k, u] else -1 for u in (s, 1 - s)],
                )

    def test_labels_and_other_translation_excluded(self):
        z = self.z.clone()
        z[:, :, 1] += 1000
        y = self.y.clone()
        y[4, 3] = ~y[4, 3]
        original = build(self.z, self.y, self.ids)
        modified = build(z, y, self.ids)
        for k in ("x", "keys", "opposite"):
            self.assertTrue(
                torch.equal(
                    original[k].reshape(8, 6, 2, 2, -1)[:, :, 0],
                    modified[k].reshape(8, 6, 2, 2, -1)[:, :, 0],
                )
            )
        same = (original["signs"] == modified["signs"]).reshape(8, 6, 2, 2, 5, 2)
        self.assertTrue(same[4, 3].all())
        self.assertEqual(int((~same).sum()), 5 * 2 * 2 * 2)

    def test_swap_edit_and_restore(self):
        saved = self.y.clone()
        base = build(self.z, self.y, self.ids)
        swapped = build(self.z.flip(3), self.y.flip(2), self.ids)
        edited = build(self.z, self.y, self.ids, edit=True)
        restored = build(self.z, self.y, self.ids)
        self.assertTrue(torch.equal(saved, self.y))
        for key, v in base.items():
            self.assertTrue(torch.equal(v, restored[key]))
            self.assertTrue(torch.equal(v[torch.arange(192) ^ 1], swapped[key]))
            if key != "signs":
                self.assertTrue(torch.equal(v, edited[key]))
        want = base["signs"].clone()
        want[::2, 0, 0] *= -1
        want[1::2, 0, 1] *= -1
        self.assertTrue(torch.equal(want, edited["signs"]))

    def test_bad_context_or_state(self):
        for value in (-1, 8, int(self.ids[1, 1])):
            ids = self.ids.clone()
            ids[1, 2] = value
            with self.assertRaises(ValueError):
                build(self.z, self.y, ids)
        with self.assertRaises(ValueError):
            build(self.z.float(), self.y, self.ids)
        self.z[1, 1, 0, 0, 4] = float("nan")
        with self.assertRaises(ValueError):
            build(self.z, self.y, self.ids)
