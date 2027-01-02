import unittest

import rtm_repair_memodaydory_filefish as f
import torch


class Test(unittest.TestCase):
    def test_information(self):
        state = f.s.State(
            torch.tensor([[-0.2, 0.2, 0.3]]), torch.tensor([[0.1, 0.3, 0.4]])
        )
        c = torch.zeros(1, 3, 2, dtype=torch.long)
        self.assertEqual(
            [f.choose(state, c, p).item() for p in f.POLICIES], [2, 0, 2, 1]
        )

    def test_questions(self):
        r = f.rf
        data = r.Trial(
            torch.ones(8, dtype=f.s.D) / 8,
            r.PAST[:2],
            torch.tensor([[1, 3, 0], [0, 2, 6]]),
            torch.ones(2, 3),
        )
        left = f.run(data, "mix", "gain_info")
        right = f.run(data._replace(questions=data.questions + 1), "mix", "gain_info")
        for key in ("actions", "map", "group", "vote", "changed", "zero"):
            self.assertTrue(torch.equal(left[key], right[key]))
