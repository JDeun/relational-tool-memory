import unittest
from unittest.mock import patch

import numpy as np
from rtm_repair_memodaybulletin_extra import centered, data, report
from rtm_repair_memodaynotice_first import ROWS as old1
from rtm_repair_memodaynotice_second import ROWS as old2


class Transfer(unittest.TestCase):
    def test_novel_materials_and_old_threshold(self):
        _, obs = data.report()
        self.assertEqual(obs["reports"].shape, (64, 4, 2))
        self.assertTrue({"source", "truth", "target"}.isdisjoint(obs))
        new = set(obs["reports"].flat) | set(obs["questions"])
        self.assertEqual(len(new), 320)
        self.assertTrue(new.isdisjoint(np.asarray(old1 + old2).flat))
        self.assertFalse(any(c.isdigit() for s in new for c in s))
        for pairs in obs["reports"]:
            self.assertEqual(len(set(map(tuple, pairs))), 4)
            for source in pairs.T:
                self.assertEqual(len(set(source)), 2)
        med = np.arange(64).reshape(2, 2, 2, 8)
        with (
            patch.object(data, "read", return_value=obs),
            patch.object(centered, "read", return_value={"median": med}) as read,
            patch.dict(data.PINS, {8873: "public", 8870: "old"}),
        ):
            _, ep = report()
            read.assert_called_once_with(8870)
            np.testing.assert_array_equal(ep["median"], med)
            np.testing.assert_array_equal(
                np.sort(ep["order"], axis=1), np.tile(np.arange(5), (8, 1))
            )
            np.testing.assert_array_equal(
                ep["choice"][obs["calls"] == 1],
                (obs["probe"][:, 1] == obs["probe"][:, 2])[obs["calls"] == 1],
            )
