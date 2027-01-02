"""Hand-derived source-pair effects for exact four-component attribution."""

import sys
import unittest

from rtm_repair_memodaydory_parity import decompose


def events(*rows):
    """Specify only the nonzero [A,B] counts by component index."""
    counts = [[0, 0] for _ in range(4)]
    for j, a, b in rows:
        counts[j] = [a, b]
    return counts


class Parity(unittest.TestCase):
    def assertEffects(self, args, fixed, lost, masks):
        result = decompose(*args)
        self.assertEqual(result, {"fixed": fixed, "lost": lost, "masks": masks})
        self.assertTrue(all(type(x) is bool for r in result["masks"] for x in r))
        for key in ("fixed", "lost"):
            self.assertTrue(all(type(x) is int for r in result[key] for x in r))

    def test_unchanged_outputs_and_signed_zero(self):
        # Different direct and baseline margins. n = 2x - d gives o=e=0.
        self.assertEffects(
            ((3, -4), (-0.0, 1), (6, -9), (0, 1), (True, False)),
            events(),
            events(),
            [[False, True]] * 16,
        )

    def test_single_component_in_each_slot(self):
        # Each active component alone crosses both thresholds. Common effects
        # change both decisions in the same direction, contrasts in opposite ones.
        for j, x, p, n in (
            (0, (-1, -1), (1, 1), (-3, -3)),
            (1, (-1, 1), (1, -1), (-3, 3)),
            (2, (-1, -1), (1, 1), (1, 1)),
            (3, (-1, 1), (1, -1), (1, -1)),
        ):
            contrast = j % 2 == 1
            masks = [
                [True, not contrast] if k & (1 << j) else [False, contrast]
                for k in range(16)
            ]
            with self.subTest(j=j):
                self.assertEffects(
                    (x, p, n, x, (True, False)),
                    events((j, 24, 24 if contrast else 0)),
                    events() if contrast else events((j, 0, 24)),
                    masks,
                )

    def test_canceling_components_can_fix_and_lose_despite_zero_net(self):
        # Odd common +2, even common -2. Only the 12 orders that add +2
        # first ever leave the negative class. Returning to zero reverses it.
        z = (0, 0)
        self.assertEffects(
            (z, z, (-4, -4), z, (True, False)),
            events((0, 12, 0), (2, 0, 12)),
            events((0, 0, 12), (2, 12, 0)),
            [[(k & 5) == 1] * 2 for k in range(16)],
        )

    def test_four_components_interact_differently_on_each_answer(self):
        # A starts at -2 and receives four units. Only the third addition
        # changes its class, with six orders per component. B starts at zero
        # and receives +1,-1,+1,-1. Each positive addition changes B in six
        # first-place orders and four orders after one sign of each kind.
        x = (-2, 0)
        self.assertEffects(
            (x, (2, 0), x, x, (True, False)),
            [[6, 0], [6, 10], [6, 0], [6, 10]],
            events((0, 0, 10), (2, 0, 10)),
            [[k in (7, 11, 13, 14, 15), k in (1, 4, 5, 7, 13)] for k in range(16)],
        )

    def test_extreme_dyadics_and_exact_cancellation(self):
        tiny = float.fromhex("0x1p-1074")
        huge = sys.float_info.max
        z = (0, 0)
        # Either common component alone is half the smallest subnormal.
        self.assertEffects(
            (z, (tiny, tiny), z, z, (True, True)),
            events((0, 12, 12), (2, 12, 12)),
            events(),
            [[bool(k & 5)] * 2 for k in range(16)],
        )
        # A large negative odd term and large positive even term sum to
        # exactly tiny. The even effect wins regardless of addition order.
        self.assertEffects(
            (z, (tiny, tiny), (huge, huge), z, (True, False)),
            events((2, 24, 0)),
            events((2, 0, 24)),
            [[bool(k & 4)] * 2 for k in range(16)],
        )
        # The odd contrast is twice the largest finite binary64 value.
        h = (huge, -huge)
        self.assertEffects(
            (h, h, h, (-huge, huge), (True, False)),
            events((1, 24, 24)),
            events(),
            [[bool(k & 2), not bool(k & 2)] for k in range(16)],
        )

    def test_type_shape_and_finiteness_guards(self):
        args = [(0, 0)] * 4 + [(False, True)]
        for i in range(4):
            for bad in (
                [0, 0],
                (),
                (1,),
                (1, 2, 3),
                (True, 1),
                (1, "2"),
                (1, None),
                (float("nan"), 0),
                (0, float("inf")),
                (-float("inf"), 0),
            ):
                with self.subTest(i=i, bad=bad), self.assertRaises(ValueError):
                    decompose(*args[:i], bad, *args[i + 1 :])
        for bad in ((1, 0), (True, 1), [True, True], (False,), (), None):
            with self.subTest(y=bad), self.assertRaises(ValueError):
                decompose(*args[:4], bad)
