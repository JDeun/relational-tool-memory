import unittest

import rtm_repair_memodaydory_brownquail as t


class Revision(unittest.TestCase):
    def test_edit(self):
        data = (4, None, [3], None, t.np.array([0]))
        for e in [
            t.Edit(4, 1, 0, 1),
            t.Edit(3, 2, 0, 1),
            t.Edit(3, 1, 1, 0),
            t.Edit(3, 1, 0, 0),
        ]:
            with self.assertRaises(ValueError):
                t.replay(data, [e])
        self.assertEqual([q[-1][0] for q in t.versions(data)], [1, 0, 1, 0])
        self.assertEqual(data[-1][0], 0)
