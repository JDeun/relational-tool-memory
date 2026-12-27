import unittest

import rtm_repair_memodaydory_redknot as r
import torch


class HandChecks(unittest.TestCase):
    def test_identify_and_reject_inconsistent(self):
        observations = [(0, 0, 1), (0, 1, 0), (1, 0, 1), (1, 1, 0)]
        self.assertEqual(r.identify(observations), (1, 1))
        with self.assertRaises(ValueError):
            r.identify(observations[:-1] + [(1, 1, 1)])
        with self.assertRaises(ValueError):
            r.identify(observations[:3])

    def test_markers_excluded(self):
        ids = torch.tensor([[99, 1, 3, 5, 7, 2, 4, 6, 8, 77]] * 2)
        self.assertEqual(
            r.fields(ids, torch.tensor([1, 0])).tolist(), [[2, 4, 6, 8], [1, 3, 5, 7]]
        )

    def test_sorted_token_orientation_zero_and_rms(self):
        table = torch.tensor(
            [[2, 3], [-2, 3], [4, 0], [6, 1], [8, 1], [2, 2], [1, 0], [5, 2]], dtype=r.F
        )
        tokens = torch.tensor([[1, 3, 5, 7], [0, 2, 4, 6]])
        geom = r.geometry(table, tokens)
        self.assertEqual(geom.axis[0].tolist(), [-1, 0])
        self.assertEqual(geom.inverse_rms[1].item(), 0)
        centered = table[tokens] - geom.mean
        self.assertEqual(geom.vector(centered).tolist(), [[1, 0], [1, 0]])
        head = r.Head(
            torch.tensor([1.0, 0.0], dtype=r.F), torch.tensor([1.5, 2.5], dtype=r.F)
        )
        query = centered + 1.0
        torch.testing.assert_close(
            r.expand(head, geom, query), head.score(geom.vector(query))
        )
        with self.assertRaises(ValueError):
            r.geometry(table, tokens[:1])

    def test_balanced_orthogonal_and_linear(self):
        x = torch.tensor([[1, 1], [1, -1], [-1, 1], [-1, -1]], dtype=r.F)
        head = r.fit(x, torch.tensor([0, 1, 1, 0]))
        self.assertEqual(head.score(x).tolist(), [0.0] * 4)
        linear = r.fit(x + 7, torch.tensor([1, 1, 0, 0]))
        torch.testing.assert_close(linear.score(x + 7), x[:, 0] * 4 / 4.001)

    def test_changes_count_unordered_pairs(self):
        out = torch.zeros((16, 16), dtype=torch.long)
        out[:, 0] = 1
        self.assertEqual(r.changes(out, 0), 16 * 15)
        self.assertEqual(r.changes(out, 1), 0)

    def test_write_location_and_opposite(self):
        class Squared:
            def layer(self, x, j):
                if j != 0:
                    raise ValueError(j)
                return x.square()

        embedding = torch.arange(10, dtype=r.F).reshape(10, 1)
        ids = torch.arange(10).reshape(1, 10)
        geom = r.Geometry(
            torch.zeros((4, 1), dtype=r.F),
            torch.ones((4, 1), dtype=r.F),
            torch.ones(1, dtype=r.F),
        )
        x, _ = r.features(
            Squared(), embedding, ids, torch.tensor([0]), geom, opposite=True
        )
        self.assertAlmostEqual(x["internal"].item(), (9 + 0.15 * 24) ** 2)
        self.assertAlmostEqual(x["opposite"].item(), (9 + 0.15 * 5 * 6 * 7 * 8) ** 2)
        self.assertAlmostEqual(x["output"].item(), 81 + 0.15 * 24)
        self.assertEqual(x["removed"].item(), 81)


if __name__ == "__main__":
    unittest.main()
