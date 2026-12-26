"""RETINA hand checks independent of the registered matrices."""

import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_retina as r


class RetinaTest(unittest.TestCase):
    def test_merged_knot_is_continuous(self):
        args = (((Q(1, 2),), (Q(0),)), (Q(1), Q(2)), (Q(1),))
        layout = r.geometry(*args)
        self.assertEqual(layout[0].knots, (Q(1, 2),))
        self.assertEqual(layout[0].members, ((0, 1),))
        reader = r.compile_query(*args, layout, (Q(2), Q(1)))
        self.assertEqual(reader[0].lines, ((1, 4), (3, 0)))
        for right in (True, False):
            self.assertEqual(r.read(reader, Q(1, 2), right), (3,))
        self.assertEqual(r.read(reader, Q(1, 4)), (2,))
        self.assertEqual(r.read(reader, Q(2)), (3,))

    def test_zero_knot_and_negative_extension(self):
        args = (((Q(1), Q(1, 2)),), (Q(2),), (Q(1), Q(0)))
        layout = r.geometry(*args)
        self.assertEqual(layout[0].knots, (0,))
        self.assertEqual(layout[1].knots, ())
        reader = r.compile_query(*args, layout, (Q(-3),))
        self.assertEqual(r.read(reader, Q(-1)), (3, Q(-3, 2)))
        self.assertEqual(r.read(reader, Q(2)), (-3, Q(-3, 2)))

    def test_no_update_needs_no_thresholds(self):
        args = (((Q(1, 3),),), (Q(0),), (Q(5),))
        layout = r.geometry(*args)
        reader = r.compile_query(*args, layout, (Q(6),))
        self.assertEqual(reader[0].lines, ((2, 0),))
        self.assertEqual(r.resources(layout, 1)["max_lookup_products"], 0)
        self.assertEqual(r.read(reader, Q(10)), (2,))

    def test_orthogonal_read_can_change_after_clipping(self):
        args = (((Q(1, 2),), (Q(0),)), (Q(1), Q(1)), (Q(1),))
        layout = r.geometry(*args)
        signed = r.compile_query(*args, layout, (Q(1), Q(-1)))
        positive = r.compile_query(*args, layout, (Q(1), Q(1)))
        self.assertIs(signed[0].knots, positive[0].knots)
        self.assertEqual(r.read(signed, Q(1, 4)), (Q(1, 2),))
        self.assertEqual(r.read(signed, Q(3, 4)), (Q(1, 4),))
        self.assertEqual(r.read(positive, Q(3, 4)), (Q(7, 4),))
        self.assertEqual(r.read(signed, Q(1, 4)), (Q(1, 2),))

    def test_storage_shares_group_keys(self):
        layout = (r.Layout((Q(1, 2),), ((0, 1),)), r.Layout((), ()))
        cost = r.resources(layout, 2)
        self.assertEqual(cost["fixed_reader_scalars"], 7)
        self.assertEqual(cost["geometry_indices"], 5)
        self.assertEqual(cost["per_query_scalars"], 6)
        self.assertEqual(cost["new_query_products"], 8)
        self.assertEqual(cost["reusable_total_scalars"], 15)

    def test_negative_factor_rejected(self):
        with self.assertRaises(ValueError):
            r.geometry(((Q(1),),), (Q(-1),), (Q(1),))
