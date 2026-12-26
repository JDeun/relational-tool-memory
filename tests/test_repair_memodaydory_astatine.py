import unittest

import rtm_repair_memodaydory_astatine as a
import torch


class TestAstatine(unittest.TestCase):
    def setUp(self):
        self.obs = torch.ones((2, 15), dtype=a.DT)
        self.obs[1, 3] = -1
        self.obs[1, 8] = -1
        self.w = torch.arange(42, dtype=a.DT).reshape(7, 6) / 10
        self.state = a.Ledger(self.obs, 1, 2, self.w)

    def check_replay(self):
        terms = a.br.features(self.state.obs, 1, 2)
        torch.testing.assert_close(terms, self.state.terms, atol=1e-12, rtol=0)
        torch.testing.assert_close(
            a.writes(terms, self.w), self.state.delta, atol=1e-12, rtol=0
        )

    def test_flip_undo_redo(self):
        initial = self.state.delta.clone()
        pointer = self.state.delta.data_ptr()
        self.check_replay()
        self.state.flip(5)
        target = self.state.delta.clone()
        self.assertTrue(torch.equal(self.state.sums[:, 0], torch.tensor([0, 2])))
        self.assertTrue(torch.equal(initial[:, 3], target[:, 3]))
        self.assertFalse(torch.equal(initial, target))
        self.check_replay()
        self.state.undo()
        torch.testing.assert_close(initial, self.state.delta)
        self.state.redo()
        torch.testing.assert_close(target, self.state.delta)
        self.assertEqual(pointer, self.state.delta.data_ptr())
        self.check_replay()

    def test_alias(self):
        alias = self.state.copy(9)
        other = self.state.copy(alias)
        self.state.flip(9)
        self.assertTrue(torch.equal(self.state.resolve(other), -self.obs[:, 9]))
        self.assertTrue(torch.equal(self.state.original, self.obs))
        self.check_replay()

    def test_nested(self):
        for col in (3, 7, 8, 10):
            self.state.flip(col)
            self.check_replay()
        for _ in range(4):
            self.state.undo()
            self.check_replay()
        self.assertTrue(torch.equal(self.state.obs, self.obs))

    def test_branch(self):
        self.state.flip(3)
        self.state.undo()
        self.state.flip(4)
        with self.assertRaises(IndexError):
            self.state.redo()

    def test_invalid(self):
        with self.assertRaises(ValueError):
            self.state.flip(0)
        with self.assertRaises(IndexError):
            self.state.resolve(20)
        with self.assertRaises(IndexError):
            self.state.undo()


if __name__ == "__main__":
    unittest.main()
