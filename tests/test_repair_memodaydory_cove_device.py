"""COVE unit fixtures use handcrafted texts and mock all random events."""

import unittest
from unittest.mock import call, patch

import rtm_repair_memodaydory_cove_device as d

SEED = b"test-only"
BITS = [0, 1, 1, 0]


def _toy(secret, tool, i, purpose, count):
    if secret != SEED:
        raise ValueError("Not a fixture")
    if purpose.startswith("state/"):
        return BITS[int(purpose[-1])]
    if purpose.startswith("unrelated/"):
        return int(purpose[-1]) % 2
    if purpose.endswith("/error"):
        return 2
    if purpose.endswith("/reference"):
        return 1
    raise ValueError("Unexpected random event")


class CoveDevice(unittest.TestCase):
    def test_dimensions_and_domains(self):
        for bad in (b"", None, "not bytes", bytearray(b"abc")):
            with self.assertRaises(ValueError):
                d._validate(bad, 0, 0)
        for bad in (False, -1, 16, 2.0):
            with self.assertRaises(ValueError):
                d._validate(SEED, bad, 0)
            with self.assertRaises(ValueError):
                d._validate(SEED, 0, bad)
        for bad in (0.0, False, -1, 4):
            with self.assertRaises(ValueError):
                d.probe(SEED, 0, 0, bad)
        with patch.object(
            d.hmac, "digest", side_effect=[b"\xff" * 32, b"\xfa\x12"]
        ) as digest:
            self.assertEqual(d._draw(SEED, 0, 0, "toy", 10), 8)
            digest.assert_called_with(SEED, b"cove-v1/0/0/toy/1", "sha256")

    def test_reference_and_change_are_two_calls(self):
        for arm in range(4):
            for ref in (0, 1):
                for bit in (0, 1):
                    self.assertEqual(d._invoke(arm, ref, 0, bit), ref)
                    self.assertEqual(d._invoke(arm, ref, 1, bit), ref ^ bit)
        with self.assertRaises(ValueError):
            d._invoke(4, 0, 0, 0)

    @patch.object(d, "_draw", side_effect=_toy)
    def test_single_probe_never_opens_another_arm(self, draw):
        for arm, bit in enumerate(BITS):
            draw.reset_mock()
            with patch.object(d, "_invoke", wraps=d._invoke) as invoke:
                self.assertEqual(d.probe(SEED, 4, 6, arm), [1, 1 ^ bit])
                self.assertEqual(
                    invoke.call_args_list, [call(arm, 1, 0, bit), call(arm, 1, 1, bit)]
                )
            self.assertEqual(
                draw.call_args_list,
                [
                    call(SEED, 4, 6, f"state/{arm}", 2),
                    call(SEED, 4, 6, f"probe/{arm}/reference", 2),
                    call(SEED, 4, 6, f"probe/{arm}/error", 10),
                ],
            )

    @patch.object(d, "_draw", side_effect=_toy)
    def test_history_only_and_signal_order(self, draw):
        for signal in range(4):
            draw.reset_mock()
            with (
                patch.object(d, "truth", side_effect=AssertionError),
                patch.object(d, "probe", side_effect=AssertionError),
            ):
                past = d.history(SEED, 2, 8 + signal)
            self.assertEqual(len(past), 6)
            self.assertEqual(past[4:], [signal, [0, 1, 0]])
            self.assertEqual(past[0], [[1, 0]] * 3)
            self.assertEqual(past[1], [[1, 1]] * 3)
            self.assertEqual(past[2], [[1, 0]] * 3)
            self.assertEqual(past[3], [[1, int(signal == 0)]] * 3)
            keys = [
                c.args[3] for c in draw.call_args_list if c.args[3].startswith("past/")
            ]
            self.assertEqual(len(set(keys)), 24)
            self.assertFalse(
                any(c.args[3].startswith("probe/") for c in draw.call_args_list)
            )
            for lane in past[:4]:
                for ref, output in lane:
                    self.assertEqual(ref ^ output, (1 - ref) ^ (1 - output))

    def test_noise_thresholds_over_decimal_digits(self):
        for signal, c_rate in enumerate((1, 3, 5, 8)):
            wrong = [0] * 4
            wrong_probe = [0] * 4
            for digit in range(10):

                def toy(secret, tool, i, purpose, count, digit=digit):
                    if purpose.endswith("/error"):
                        return digit
                    return _toy(secret, tool, i, purpose, count)

                with patch.object(d, "_draw", side_effect=toy):
                    past = d.history(SEED, 11, signal)
                    for arm, bit in enumerate(BITS):
                        a, b = past[arm][0]
                        wrong[arm] += a ^ b ^ bit
                        a, b = d.probe(SEED, 11, signal, arm)
                        wrong_probe[arm] += a ^ b ^ bit
            self.assertEqual(wrong, [3, 3, 2, c_rate])
            self.assertEqual(wrong_probe, [2, 2, 1, 1])

    @patch.object(d, "_draw", side_effect=_toy)
    def test_full_fixture_matches_individual_access(self, draw):
        self.assertEqual(d.truth(SEED, 1, 0), BITS)
        self.assertEqual(
            draw.call_args_list,
            [call(SEED, 1, 0, f"state/{arm}", 2) for arm in range(4)],
        )
        args = (SEED, 1, 0)
        fixture = d.world(*args)
        self.assertEqual(
            fixture,
            {
                "history": d.history(*args),
                "truth": BITS,
                "probes": [d.probe(*args, a) for a in range(4)],
            },
        )
        self.assertEqual(fixture, d.world(*args))

    def test_handwritten_segments(self):
        # This does not materialize any actual prompts.
        tools = ("X", "Y")
        pair = (
            ("do {chosen}", "go", "stop", "{other} then {chosen}"),
            ("{chosen} 작업", "시작", "정지", "{other} 대신 {chosen}"),
        )
        rows = d._segments(
            tools, (pair, pair), (("a", "b"), ("가", "나")), (" en", " ko")
        )
        self.assertEqual(len(rows), 24)
        self.assertEqual(
            [b.strip() for _, b, _ in rows[:6]],
            ["do a", "do b", "go", "stop", "b then a", "a then b"],
        )
        self.assertEqual(
            [b.strip() for _, b, _ in rows[6:12]],
            ["가 작업", "나 작업", "시작", "정지", "나 대신 가", "가 대신 나"],
        )
        for k in (0, 6, 12, 18):
            panel = rows[k : k + 6]
            self.assertEqual(len({x for x, _, _ in panel}), 1)
            self.assertEqual(len({z for _, _, z in panel}), 1)
            self.assertTrue(all(("X" if k < 12 else "Y") in x for x, _, _ in panel))
