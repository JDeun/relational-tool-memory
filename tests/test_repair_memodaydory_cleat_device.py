"""CLEAT tests with one fictional device, toy words and a short crossing."""

import unittest
from collections import defaultdict
from itertools import product
from unittest.mock import patch

import rtm_repair_memodaydory_cleat_device as device

_FRAME = (("off", "on"), ("!off", "!on"), ("keep", "reverse"))
_TOY = (
    (0, 0, 0, 0),
    (1, 0, 0, 1),
    (0, 1, 1, 0),
    (1, 1, 1, 1),
    (1, 1, 0, 0),
    (0, 0, 1, 1),
    (0, 1, 0, 1),
    (1, 0, 1, 0),
)


def _change(pair):
    before, after = pair
    return before[0] ^ before[1] ^ after[0] ^ after[1]


class CleatDevice(unittest.TestCase):
    def test_layout_without_rendering(self):
        self.assertEqual(len(set(device._NAMES[True] + device._NAMES[False])), 16)
        self.assertEqual(device._CONFIGS, ((0, 0), (0, 1), (1, 0), (1, 1)))
        self.assertEqual(device._ROLES, tuple(product((0, 1), repeat=3)))
        self.assertEqual(device._SITUATIONS, tuple(product((0, 1), repeat=4)))
        for ko in (0, 1):
            for train, valid in zip(
                device._FRAMES[True][ko], device._FRAMES[False][ko], strict=True
            ):
                self.assertTrue(set(train).isdisjoint(valid))
        for args in (
            (b"x", True, "visible"),
            (b"x" * 32, 1, "targets"),
            (b"x" * 32, True, "other"),
        ):
            with self.assertRaises(ValueError):
                device.build(*args)

    def test_toy_negation_correction_and_observation(self):
        for value, neg, fix in product((0, 1), repeat=3):
            first = ("!" if neg else "") + ("on" if (value + neg + fix) % 2 else "off")
            last = "reverse" if fix else "keep"
            self.assertEqual(
                device._predicate(_FRAME, value, neg, fix), f" {first} {last}"
            )
        for shared, bias in product((0, 1), repeat=2):
            self.assertEqual(
                device._observe(shared, bias),
                [bias, bias ^ shared, bias ^ (1 - shared)],
            )
        with patch.object(
            device.hmac, "digest", side_effect=[b"\xff\xff", b"\x00\x08"]
        ) as attempts:
            self.assertEqual(device._draw(b"toy", "toy", 3), 2)
            self.assertEqual(attempts.call_count, 2)

    def test_small_paired_fixture(self):
        with (
            patch.object(device, "_NAMES", {True: ("ToyX",), False: ("ToyY",)}),
            patch.object(device, "_ROLES", ((0, 0, 0),)),
            patch.object(device, "_SITUATIONS", _TOY),
            patch.object(
                device, "_FRAMES", dict.fromkeys((True, False), (_FRAME, _FRAME))
            ),
        ):
            self._check_toy()

    def _check_toy(self):
        key = b"t" * 32
        with patch.object(
            device, "_current", side_effect=AssertionError("Premature current calls")
        ):
            prompts, history, hidden = device.build(key, False, "visible")
        self.assertIsNone(hidden)
        self.assertEqual(set(history), {"slots", "calibration", "audit"})
        self.assertEqual(len(prompts), 2 * len(_TOY) * 4)
        for t in (0, 1):
            self._check_history(t, history["calibration"][t], history["audit"][t])
        for phase in ("probes", "targets"):
            with patch.object(device, "_measure", wraps=device._measure) as calls:
                displayed, public, extra = device.build(key, False, phase)
            self.assertEqual((displayed, public), (prompts, history))
            current = [
                c.args[1]
                for c in calls.call_args_list
                if c.args[1].startswith("current/")
            ]
            self.assertEqual(len(current), 2 * len(_TOY))
            self.assertEqual(len(set(current)), len(current))
            if phase == "probes":
                self.assertEqual(set(extra), {"probes"})
                self.assertTrue(all(name.endswith("/instrument") for name in current))
                probes = extra["probes"]
            else:
                self.assertEqual(set(extra), {"calls", "meta"})
                self.assertTrue(all(name.endswith("/primary") for name in current))
                target = extra

        groups = defaultdict(list)
        for prompt, slots, meta, pair, probe in zip(
            prompts,
            history["slots"],
            target["meta"],
            target["calls"],
            probes,
            strict=True,
        ):
            t, x, other, neg, fix, front, ko, role, p, now = meta
            self.assertEqual((role, p), (t, t))
            self.assertEqual(slots, [t, front])
            self.assertEqual(_change(pair), x ^ (1 - now))
            settings = (other, x) if role else (x, other)
            situation = (*settings, neg, fix)
            groups[t, situation].append((front, ko, pair, probe, now))
            self.assertEqual(
                prompt, device._render("ToyY", _FRAME, situation, front, ko)
            )
        self.assertEqual(len(groups), 2 * len(_TOY))
        for t in (0, 1):
            disturbances = errors = 0
            for situation in _TOY:
                rows = groups[t, situation]
                self.assertEqual(
                    sorted(row[:2] for row in rows), list(product((0, 1), repeat=2))
                )
                self.assertTrue(all(row[2:] == rows[0][2:] for row in rows))
                for col in (2, 3):
                    self.assertEqual(len({id(row[col][0]) for row in rows}), 4)
                u = t ^ rows[0][4]
                disturbances += u
                errors += _change(rows[0][3]) ^ u
            self.assertEqual(disturbances, 6 if t else 2)
            self.assertEqual(errors, 4)

    def _check_history(self, t, calibration, audit):
        self.assertEqual(len(calibration), 4)
        for config, six in zip(device._CONFIGS, calibration, strict=True):
            self.assertEqual(len(six), 6)
            y = [_change(first) for first, _ in six]
            z = [_change(ref) for _, ref in six]
            self.assertEqual((sum(y), sum(z)), (3, 3))
            u = [bit ^ config[t] ^ (1 - t) for bit in y]
            for side in (0, 1):
                self.assertEqual(
                    sum(v != w for v, w in zip(u, z, strict=True) if v == side), 1
                )
        self.assertEqual(len(audit), 16)
        u = [_change(first) ^ (1 - t) for first, _ in audit]
        self.assertEqual(sum(u), 6 if t else 2)
        self.assertEqual(
            sum(v ^ _change(ref) for v, (_, ref) in zip(u, audit, strict=True)), 4
        )
