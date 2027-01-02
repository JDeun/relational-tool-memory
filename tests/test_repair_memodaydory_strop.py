"""Small STROP cases, independent of the full sweep."""

import unittest

import rtm_repair_memodaydory_strop as s

KEEP = (0, 1)
INVERT = (1, 0)
ON = (1, 1)
OFF = (0, 0)


class Strop(unittest.TestCase):
    def test_noncommuting_forced_final(self):
        self.assertEqual(s.Slot(INVERT, ON).affine(), s.Line(0, 1))
        self.assertEqual(s.Slot(ON, INVERT).affine(), s.Line(0, 0))
        self.assertEqual(s.Slot(INVERT, INVERT).affine(), s.Line(1, 0))
        with self.assertRaises(ValueError):
            s.recover((0, -1))

    def test_skip_forced_and_unrelated(self):
        slots = (s.Slot(INVERT, OFF), s.Slot(KEEP, KEEP))

        def forbidden(_):
            self.fail("No body read should be needed")

        for name in ("AND", "A"):
            self.assertEqual(
                s.execute(s.RELATIONS[name], slots, forbidden),
                s.State(slots, (None, None), 0),
            )

    def test_reactivate_other_then_withdraw(self):
        reads = []

        def read(i):
            reads.append(i)
            return 1

        relation = s.RELATIONS["AND"]
        slots = (s.Slot(INVERT, OFF), s.Slot(KEEP, KEEP))
        old = s.execute(relation, slots, read)
        new = s.execute(relation, s.replace(slots, 0, ON), read, old)
        self.assertEqual(new.active, (None, 1))
        self.assertEqual(new.decision, 1)
        self.assertIs(new.slots[1], slots[1])
        self.assertEqual(s.execute(relation, slots, read, new), old)
        self.assertEqual(reads, [1])

    def test_final_only_edit(self):
        slots = (s.Slot(KEEP, INVERT), s.Slot(INVERT, INVERT))
        relation = s.RELATIONS["XOR"]
        old = s.execute(relation, slots, lambda i: i)
        new = s.execute(relation, s.replace(slots, 1, KEEP), self.fail, old)
        self.assertEqual(old.active, new.active)
        self.assertNotEqual(old.decision, new.decision)
        with self.assertRaises(ValueError):
            s.execute(relation, (s.Slot(INVERT, KEEP), slots[1]), self.fail, old)
