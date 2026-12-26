import unittest

import rtm_carry_online_budget_confirmation_source_scope_stop as s


class TestTargetStop(unittest.TestCase):
    def test_both_archived_stages_are_pinned(self):
        s.score.source.prev.verify(s.previous.DEST, s.LOCK)
        s.score.source.prev.verify(s.run.DEST, s.previous.FORECAST)

    def test_first_probe_withholds_unused_answer(self):
        def responses():
            yield 1, 0
            raise AssertionError("Read after target was resolved")

        changed, rows, _, n = s.prefix([0] * 9 + [1], responses(), (0, 0))
        self.assertFalse(changed)
        self.assertEqual(len(rows), 9)
        self.assertEqual(n, 1)

    def test_pair_and_shared_need_second_probe(self):
        for expected in (0, 1):
            change, records, _, n = s.prefix(
                [0] * 9 + [1], iter(((1, 1), (2, expected))), (3, 1)
            )
            self.assertEqual(change, bool(expected))
            self.assertEqual(n, 2)
            self.assertEqual(
                any(o.kind == "intervention" for o in records), bool(expected)
            )

    def test_out_of_order_probes_rejected(self):
        with self.assertRaises(ValueError):
            s.prefix([1] * 9 + [0], iter(((0, 1),)), (2, 0))
