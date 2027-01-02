import unittest

import rtm_repair_memodaydory_windward as w


class WindwardTest(unittest.TestCase):
    def test_likelihood(self):
        record = ((0, 0), (1, 1), (1, 1), (1, 1))
        self.assertEqual(w.likelihood(record, 0, 0, 1), 3**8)
        self.assertEqual(w.likelihood(record, 0, 0, 2), 3**6)
        self.assertEqual(w.likelihood(record, 1, 0, 1), 1)

    def test_responses(self):
        self.assertEqual(w.responses(8, 8), (0, 64, 64, 64))
        self.assertEqual(w.responses(0, 0), (0, 0, 64, 64))
        self.assertEqual(w.responses(4, 4), (32, 48, 32, 48))

    def test_ideal_check(self):
        # With Y=0, X=0 the target equals G. D has precision 7/8.
        rows = [[8, 0, 8, 0]] + [[7, 0, 1, 0], [1, 0, 7, 0]] * 3
        joint, prod = w.Policy(rows).decide(w.responses(0, 0))
        self.assertEqual(joint.choices, (1, 2, 3))
        self.assertEqual(joint.net, (512, 864, 864, 864))
        self.assertEqual(prod.true_net, joint.net)
        self.assertEqual(prod.choices, joint.choices)
        self.assertEqual(joint.ties, (16, 0, 0, 0))

    def test_exact_cost_tie(self):
        rows = [[32, 0, 32, 0]] + [[17, 0, 15, 0], [15, 0, 17, 0]] * 3
        for plan in w.Policy(rows).decide(w.responses(0, 0)):
            self.assertEqual(plan.choices, (0, 1, 2, 3))
            self.assertEqual(plan.true_net, (2048,) * 4)

    def test_product_read_damage(self):
        # X=1,Y~3/4 and G=R~1/3. The true 1 mass is 80/192,
        # but the factored approximation predicts 112/192.
        self.assertEqual(w.factor([2, 0, 0, 1]), (4, 2, 2, 1))
        rows = [[4, 0, 0, 2]] + [[2, 0, 0, 1], [2, 0, 0, 1]] * 3
        joint, prod = w.Policy(rows).decide(w.responses(8, 6))
        self.assertEqual(joint.choices, (0,))
        self.assertEqual(prod.choices, (0,))
        self.assertEqual(joint.net[0], 224)
        self.assertEqual(prod.true_net[0], 160)

    def test_endpoint_of_channel(self):
        # Final bypass matches G3 with weight 7/8 in every state.
        rows, causes = w.channels(((1, 0),) * 4, 1)
        self.assertEqual(causes[0][0], 3 * causes[0][1])
        for i, mass in enumerate(rows[0]):
            self.assertEqual(8 * rows[5][i], mass * (7 if i < 2 else 1))
            self.assertEqual(8 * rows[6][i], mass * (1 if i < 2 else 7))
