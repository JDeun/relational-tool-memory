import unittest

import rtm_repair_memodaydory_autumnlakekite as m


class Future(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = m.a.c.fit(185956001)
        cls.params = m.fit(185956001, cls.model, 48)

    def test_answers(self):
        for k in range(8):
            info = m.trial(185956101 + k, k, self.model, self.params, 32)["info"]
            self.assertEqual(info["later_memory"][:2], [0, 0])
            self.assertLessEqual(info["later_memory"][4], info["ask"][0])

    def test_no_request(self):
        self.assertEqual(
            m.later(None, None, None, None, None, m.np.zeros(10, bool))[0].size, 0
        )
