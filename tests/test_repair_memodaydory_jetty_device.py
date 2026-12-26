"""Synthetic JETTY fixtures only. Never materialize the experimental panel."""

import unittest
from unittest.mock import call, patch

import rtm_repair_memodaydory_jetty_device as d

SEED = b"toy-seed-only"
BITS = [1, 0, 1, 1]


def toy(secret, tool, i, purpose, count):
    if secret != SEED:
        raise ValueError("Toy key expected")
    if purpose.startswith("state/"):
        return BITS[int(purpose[-1])]
    if purpose.startswith("unrelated/"):
        return int(purpose[-1]) % 2
    if purpose == "archive-shift":
        return 1
    if purpose.endswith("/reference"):
        return 1
    if purpose.endswith("/error"):
        return 0 if purpose == "past/1/3/error" else 9
    raise ValueError("Unknown event")


def effects(pairs):
    return [x ^ y for x, y in pairs]


class JettyDevice(unittest.TestCase):
    def test_domains_and_rejection(self):
        for bad in ("", b"", False, None):
            with self.assertRaises(ValueError):
                d._validate(bad, 2, 0)
        for bad in (True, -1, 16, 1.0):
            with self.assertRaises(ValueError):
                d._validate(SEED, bad, 0)
            with self.assertRaises(ValueError):
                d._validate(SEED, 0, bad)
        for arm in (False, 4, -1, 2.0):
            with self.assertRaises(ValueError):
                d.probe(SEED, 3, 2, arm)
        with patch.object(
            d.hmac, "digest", side_effect=[b"\xff" * 32, b"\xfc\x15"]
        ) as sample:
            self.assertEqual(d._draw(SEED, 0, 0, "toy", 10), 1)
            sample.assert_called_with(SEED, b"jetty-v1/0/0/toy/1", "sha256")

    @patch.object(d, "_draw", side_effect=toy)
    def test_shared_staleness_and_separate_noise(self, draw):
        with (
            patch.object(d, "probe", side_effect=AssertionError),
            patch.object(d, "truth", side_effect=AssertionError),
            patch.object(d, "stale", side_effect=AssertionError),
        ):
            old = d.history(SEED, 0, 5)
        self.assertEqual(len(old), 6)
        self.assertEqual(old[4:], [1, [0, 1, 0]])
        self.assertEqual(
            list(map(effects, old[:4])), [[1, 1, 1], [0, 0, 0], [1, 1, 1], [0, 1, 0]]
        )
        self.assertEqual(
            draw.call_args_list.count(call(SEED, 0, 5, "archive-shift", 8)), 1
        )
        self.assertEqual(draw.call_args_list.count(call(SEED, 0, 5, "state/3", 2)), 1)
        self.assertFalse(
            any(c.args[3].startswith("probe/") for c in draw.call_args_list)
        )
        reports = [
            c.args[3] for c in draw.call_args_list if c.args[3].startswith("past/")
        ]
        self.assertEqual(len(set(reports)), 24)
        for group in old[:4]:
            self.assertEqual(
                effects(group), effects([[x ^ 1, y ^ 1] for x, y in group])
            )

    @patch.object(d, "_draw", side_effect=toy)
    def test_isolated_live_probe(self, draw):
        for arm, bit in enumerate(BITS):
            draw.reset_mock()
            with patch.object(d, "_invoke", wraps=d._invoke) as invoke:
                self.assertEqual(d.probe(SEED, 1, 7, arm), [1, 1 ^ bit])
                self.assertEqual(
                    invoke.call_args_list, [call(arm, 1, 0, bit), call(arm, 1, 1, bit)]
                )
            self.assertEqual(
                draw.call_args_list,
                [
                    call(SEED, 1, 7, f"state/{arm}", 2),
                    call(SEED, 1, 7, f"probe/{arm}/reference", 2),
                    call(SEED, 1, 7, f"probe/{arm}/error", 10),
                ],
            )

    @patch.object(d, "_draw", side_effect=toy)
    def test_truth_and_flip_are_distinct_private_reads(self, draw):
        args = (SEED, 3, 7)
        self.assertEqual(d.truth(*args), BITS)
        self.assertEqual(
            draw.call_args_list, [call(*args, f"state/{k}", 2) for k in range(4)]
        )
        draw.reset_mock()
        self.assertEqual(d.stale(*args), 1)
        draw.assert_called_once_with(*args, "archive-shift", 8)
        self.assertEqual(
            d.world(*args),
            {
                "history": d.history(*args),
                "probes": [d.probe(*args, k) for k in range(4)],
                "truth": BITS,
            },
        )
        self.assertEqual(d.world(*args), d.world(*args))

    def test_discrete_shift_law(self):
        for signal, threshold in enumerate((0, 2, 4, 7)):
            flips = []
            for event in range(8):

                def draw(secret, t, i, purpose, count, event=event):
                    if purpose == "archive-shift":
                        self.assertEqual(count, 8)
                        return event
                    if purpose.endswith("/error"):
                        return 9
                    return toy(secret, t, i, purpose, count)

                with patch.object(d, "_draw", side_effect=draw):
                    args = (SEED, 7, 8 + signal)
                    stale = d.stale(*args)
                    flips.append(stale)
                    self.assertEqual(
                        effects(d.history(*args)[3]), [BITS[3] ^ stale] * 3
                    )
                    self.assertEqual(effects([d.probe(*args, 3)]), [BITS[3]])
                    self.assertEqual(d.truth(*args), BITS)
            self.assertEqual(sum(flips), threshold)

    def test_conditional_noise_laws(self):
        wrong_old = [0] * 4
        wrong_new = [0] * 4
        for digit in range(10):

            def draw(secret, t, i, purpose, count, digit=digit):
                if purpose.endswith("/error"):
                    self.assertEqual(count, 10)
                    return digit
                return toy(secret, t, i, purpose, count)

            with patch.object(d, "_draw", side_effect=draw):
                # The fixture forces stale=1, so compare historical C against H.
                old = d.history(SEED, 1, 3)
                for arm, live in enumerate(BITS):
                    historical = live ^ int(arm == 3)
                    x, y = old[arm][0]
                    wrong_old[arm] += x ^ y ^ historical
                    x, y = d.probe(SEED, 1, 3, arm)
                    wrong_new[arm] += x ^ y ^ live
        self.assertEqual(wrong_old, [3, 3, 2, 1])
        self.assertEqual(wrong_new, [2, 2, 1, 1])

    def test_balanced_toy_clauses(self):
        names = (("aa", "bb"), ("가", "나"))
        roles = (("cc", "dd"), ("다", "라"))
        frames = [
            [
                (
                    "choose {}",
                    "action {}",
                    "context here",
                    "reject {}" if t % 2 == 0 else "instead {}",
                ),
                (
                    "{} 선택",
                    "{} 작업",
                    "상황 설명",
                    "{} 거절" if t % 2 == 0 else "{} 정정",
                ),
            ]
            for t in range(16)
        ]
        rows = d._segments(
            [f"T{n}" for n in range(16)], frames, names, roles, ("en tail", "ko tail")
        )
        self.assertEqual(len(rows), 192)
        for tool in range(16):
            for lang in range(2):
                offset = 12 * tool + lang * 6
                group = rows[offset : offset + 6]
                self.assertEqual(len({x[0] for x in group}), 1)
                self.assertEqual({x[-1] for x in group}, {("en tail", "ko tail")[lang]})
                for j, (_, a, b, _) in enumerate(group):
                    first = (tool % 2 == 0) if j not in (2, 3) else (tool % 2 == 1)
                    valid, other = (a, b) if first else (b, a)
                    expected = (roles if j in (2, 3) else names)[lang][j % 2]
                    self.assertIn(expected, valid)
                    self.assertNotIn(expected, other)
                    if j >= 4:
                        self.assertIn(names[lang][1 - j % 2], other)
                    else:
                        self.assertEqual(other.strip(), frames[tool][lang][2])
