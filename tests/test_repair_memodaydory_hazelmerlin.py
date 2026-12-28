import unittest

import rtm_repair_memodaydory_hazelmerlin as m


class Read(unittest.TestCase):
    def test_correction(self):
        self.assertEqual(
            m.study(),
            [["1", "2", "1/2", "-1/2"], ["1/2", "1", "0", "-1/8"], ["3/4", "5/4"]],
        )
