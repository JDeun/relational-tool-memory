from unittest import TestCase

import rtm_repair_memodaydory_dovekie_device as d


class DeviceTest(TestCase):
    def test_separate_names(self):
        for lang in range(2):
            self.assertEqual(
                len({p[lang] for group in d.INVENTORIES for p in group}), 16
            )

    def test_hand_fields(self):
        for lang in range(2):
            parts = d.render(0, 0, lang, 0, 1, 0, 1, 0, 1).split(" | ")
            self.assertEqual(len(parts), 4)
            self.assertEqual([s[0] for s in parts[1:3]], ["B", "A"])
            self.assertIn(d.STATUS[lang][1], parts[1])

    def test_wrong_phase(self):
        for train, phase in ((False, "train"), (True, "targets"), (False, "fit")):
            with self.assertRaises(ValueError):
                d.build(bytes(32), train, phase)
