"""LUFF hand-built fixture. No experimental rows are rendered or measured."""

import unittest
from collections import defaultdict
from itertools import product
from unittest.mock import patch

import rtm_repair_memodaydory_luff_device as device

_FRAME = (("off", "on"), ("!off", "!on"), "redo")
_TOY_ROLES = ((1, 0, 1), (0, 1, 0))
_TOY_ROWS = ((0, 0, 0, 0), (1, 1, 1, 0), (0, 1, 0, 1), (1, 0, 1, 1), (1, 0, 0, 0))


def change(pair):
    previous, current = pair
    return previous[0] ^ previous[1] ^ current[0] ^ current[1]


class LuffDevice(unittest.TestCase):
    def test_static_layout_and_bad_inputs(self):
        self.assertEqual(len(set(device._NAMES[True] + device._NAMES[False])), 16)
        self.assertEqual(device._ROLES, tuple(product((0, 1), repeat=3)))
        self.assertEqual(device._SITUATIONS, tuple(product((0, 1), repeat=4)))
        self.assertEqual(device._CONDITIONS, ((0, 0), (0, 1), (1, 0), (1, 1)))
        for ko in (0, 1):
            for a, b in zip(
                device._FRAMES[True][ko], device._FRAMES[False][ko], strict=True
            ):
                self.assertNotEqual(a, b)
        for params in (
            (b"bad", True, "visible"),
            (b"x" * 32, 1, "visible"),
            (b"x" * 32, False, "oops"),
        ):
            with self.assertRaises(ValueError):
                device.build(*params)

    def test_toy_interventions_and_predicates(self):
        for shared, baseline in product((0, 1), repeat=2):
            self.assertEqual(
                device._observe(shared, baseline),
                [baseline, baseline ^ shared, baseline ^ (1 - shared)],
            )
        for value, negative, correction in product((0, 1), repeat=3):
            literal = "!" if negative else ""
            final = literal + ("off" if negative == value else "on")
            prior = literal + ("on" if negative == value else "off")
            self.assertEqual(
                device._predicate(_FRAME, value, negative, correction),
                " " + (prior + " redo " if correction else "") + final,
            )
        self.assertEqual(
            device._render("Toy", _FRAME, 1, (0, 1, 1, 1), 1, 0),
            ["Device Toy.", " B:", " !off redo !on", " A:", " !on redo !off"],
        )
        with patch.object(
            device.hmac, "digest", side_effect=[b"\xff\xff", b"\x00\x08"]
        ) as attempts:
            self.assertEqual(device._draw(b"toy", "fixture", 3), 2)
            self.assertEqual(attempts.call_count, 2)

    def test_toy_phase_isolation(self):
        with (
            patch.object(
                device, "_NAMES", {True: ("ToyX", "ToyY"), False: ("ToyC", "ToyD")}
            ),
            patch.object(
                device, "_FRAMES", dict.fromkeys((True, False), (_FRAME, _FRAME))
            ),
            patch.object(device, "_ROLES", _TOY_ROLES),
            patch.object(device, "_SITUATIONS", _TOY_ROWS),
        ):
            for split in (False, True):
                self._check_fixture(split)

    def _check_fixture(self, split):
        seed = b"t" * 32
        with (
            patch.object(device, "_live", side_effect=AssertionError("Premature call")),
            patch.object(device, "_measure", wraps=device._measure) as measure,
        ):
            prompts, history, hidden = device.build(seed, split, "visible")
            self.assertIsNone(hidden)
            self.assertEqual(measure.call_count, 2 * 3 * 4)
            self.assertTrue(
                all(
                    m.args[1].startswith("calibration/") for m in measure.call_args_list
                )
            )
        self.assertEqual(set(history), {"calibration", "slots"})
        self.assertEqual(len(prompts), 2 * len(_TOY_ROWS) * 4)
        with patch.object(device, "_measure", wraps=device._measure) as measure:
            p, h, observed = device.build(seed, split, "probes")
            self.assertEqual((p, h), (prompts, history))
            self.assertEqual(set(observed), {"probes"})
            current = measure.call_args_list[24:]
            self.assertEqual(len(current), 2 * len(_TOY_ROWS))
            for m in current:
                self.assertTrue(m.args[1].startswith("probes/"))
                self.assertEqual(m.args[4], (1, 1))
        with patch.object(device, "_measure", wraps=device._measure) as measure:
            p, h, target = device.build(seed, split, "targets")
            self.assertEqual((p, h), (prompts, history))
            self.assertEqual(set(target), {"meta", "calls"})
            current = measure.call_args_list[24:]
            self.assertEqual(len(current), 2 * len(_TOY_ROWS))
            self.assertTrue(
                all(m.args[1].startswith("targets/") and not m.args[5] for m in current)
            )

        groups = defaultdict(list)
        roles = {}
        for meta, measured, probe, labelled, slots in zip(
            target["meta"],
            target["calls"],
            observed["probes"],
            prompts,
            history["slots"],
            strict=True,
        ):
            tool, active, other, neg, corr, front, ko, slot, polarity, now = meta
            self.assertEqual(slots, [tool, front])
            self.assertEqual(change(measured), active ^ (1 - now))
            self.assertEqual(roles.setdefault(tool, (slot, polarity)), (slot, polarity))
            for j, switch in enumerate((front, 1 - front)):
                self.assertEqual(labelled[1 + 2 * j], (" A:", " B:")[switch])
                value = active if switch == slot else other
                self.assertEqual(
                    labelled[2 + 2 * j], device._predicate(_FRAME, value, neg, corr)
                )
            groups[tuple(meta[:5])].append((front, ko, measured, probe, now))

        self.assertEqual(set(roles.values()), {(1, 0), (0, 1)})
        self.assertEqual(len(groups), 2 * len(_TOY_ROWS))
        for tool, (slot, polarity) in roles.items():
            weak = int(slot == 1)
            calibration = history["calibration"][tool]
            expected = [
                settings[slot] ^ (1 - polarity) for settings in device._CONDITIONS
            ]
            bits = [list(map(change, block)) for block in calibration]
            self.assertEqual(bits.count(expected), 3 - weak)
            self.assertEqual(bits.count([1 - x for x in expected]), weak)
            flips = errors = 0
            for situation in _TOY_ROWS:
                rows = groups[(tool, *situation)]
                self.assertEqual(
                    sorted(row[:2] for row in rows), list(product((0, 1), repeat=2))
                )
                self.assertTrue(all(row[2:] == rows[0][2:] for row in rows))
                self.assertEqual(len({id(row[2][0]) for row in rows}), 4)
                self.assertEqual(len({id(row[3][0]) for row in rows}), 4)
                probe, now = rows[0][3:]
                flips += int(now != polarity)
                errors += int(change(probe) != now)
            self.assertEqual(flips, 4 if weak else 2)
            self.assertEqual(errors, 3)
