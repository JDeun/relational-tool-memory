import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_polestar as p


class PolestarTest(unittest.TestCase):
    def test_source_flip_before_or_after_audit(self):
        # Perfectly known ideal sign. The downstream audit must return +.
        pair = ((1, 1), (0, 0))
        up, down = p.branches(pair, "++")
        self.assertEqual(up, ((147, 147), (1, 1)))
        self.assertEqual(down, ((148, 148), (0, 0)))
        up, down = p.branches(pair, "-+")
        self.assertEqual(up, ((21, 21), (7, 7)))
        self.assertEqual(down, ((28, 28), (0, 0)))
        self.assertEqual(p.advantage(down), -Q(1, 128))
        self.assertEqual(p.advantage(up), -Q(1, 128))

    def test_opposite_actions_at_one_observation(self):
        # When the reports conflict, the original sign gives correlation
        # magnitude 3/64, the corrupted source gives only half that.
        up, down = p.branches(((64, 3), (64, -3)), "+-")
        result = p.plans(up, down)
        self.assertEqual(result["upstream"], (0,))
        self.assertEqual(result["downstream"], (1, -1))
        self.assertEqual(result["mixture"], (1, -1))
        self.assertEqual(p.advantage(up), -Q(1, 256))
        self.assertEqual(p.advantage(down), Q(1, 128))

    def test_agreement_informative_under_balanced_signs(self):
        data = p.evaluate([((), ((1, 1), (1, -1)))], 2)
        status = data["status"]
        self.assertEqual(data["observations"], 4)
        self.assertEqual(status["agree"]["audit_tv"], Q(48, 200))
        self.assertEqual(status["disagree"]["audit_tv"], 0)
        self.assertEqual(status["all"]["audit_tv"], Q(3, 16))
        self.assertEqual(status["all"]["pooled_tv"], 0)
        self.assertEqual(status["all"]["cause_accuracy"], Q(19, 32))

    def test_keep_history_when_reports_disagree(self):
        # The two equally frequent histories imply opposite known signs.
        histories = [((0,), ((1, 0), (0, 0))), ((1,), ((0, 0), (1, 0)))]
        data = p.evaluate(histories, 2)
        self.assertEqual(data["status"]["disagree"]["audit_tv"], Q(1, 4))
        self.assertEqual(data["status"]["disagree"]["pooled_tv"], 0)
        self.assertEqual(data["status"]["all"]["audit_disagreement"], 0)
        for method in p.METHODS:
            self.assertEqual(data["mean"][method]["net"], Q(63, 128))
            self.assertEqual(data["mean"][method]["audit"], 0)

    def test_net_includes_all_three_charges(self):
        pair = ((2, 2), (2, -2))
        values = p.play(pair, (1, -1))
        self.assertEqual(
            p.metrics(values, 4), {"H": 1, "checks": 1, "audit": 1, "net": Q(125, 128)}
        )
        self.assertEqual(p.metrics(p.play(pair, (0,)), 4)["net"], Q(63, 128))

    def test_tie_refuses_audit(self):
        up, down = p.branches(((32, 1), (32, -1)), "-+")
        self.assertEqual(p.advantage(down), 0)
        self.assertEqual(p.plans(up, down)["downstream"], (0,))
