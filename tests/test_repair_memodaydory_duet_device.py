"""Tiny toy checks with mocked baseline bytes. No experimental panel."""

import unittest
from unittest.mock import patch

import rtm_repair_memodaydory_duet_device as task
from rtm_repair_memodaydory_duet_posterior import posterior


class DeviceTests(unittest.TestCase):
    def test_splits(self):
        self.assertEqual(next(task.indices("train")), (0, 3, 0, 0, 0))
        self.assertEqual(next(task.indices("validation")), (8, 3, 0, 0, 0))
        for name in ("test", "locked", "Train", 0, None):
            with self.assertRaises(ValueError):
                task.indices(name)

    def test_baseline_key(self):
        with patch.object(task.hashlib, "sha256") as sha:
            sha.return_value.digest.return_value = bytes([7, 0])
            for j in (0, 1):
                call = task._device(4, 5, 1, 0, j)
                self.assertEqual(call(26, 0), 1)
                sha.assert_called_with(b"duet-v1/4/5/1/0/26")
                self.assertEqual(call(26, 1), 1 - j)

    def test_plan_precedes_observations(self):
        seen = []

        def reply(u, s):
            self.assertNotEqual((u, s), (3, 1))
            self.assertNotIn((u, s), seen)
            seen.append((u, s))
            return (u % 2) ^ (s & ((u >> 2) & 1))

        def plan(x, past, options):
            self.assertEqual(seen, [(0, 0), (0, 1), (3, 0)])
            self.assertEqual(options, [19, 21, 31])
            self.assertEqual(posterior(x, past)["prob"], 0.5)
            return 19

        with (
            patch.object(task, "_device", return_value=reply),
            patch.object(task, "choose", side_effect=plan),
        ):
            e = task.episode(1, 3, 1, 0, 2)
        self.assertEqual(set(e), {"x", "chosen", "past", "probes"})
        self.assertEqual(e["chosen"], 19)
        self.assertEqual(len(seen), 9)
        for i, probe in enumerate(e["probes"]):
            info = posterior(3, e["past"] + probe)
            self.assertEqual(info["prob"], (1, 0.5, 0.5)[i])
            self.assertEqual(len(info["causes"]), (2, 2, 4)[i])

    def test_inversion(self):
        with patch.object(task.hashlib, "sha256") as sha:
            sha.return_value.digest.return_value = bytes([0])
            e = task.episode(0, 3, 0, 1, 1)
            self.assertEqual(e["chosen"], 28)
            self.assertEqual([p[0][0] for p in e["probes"]], [28, 21, 31])
            self.assertEqual(e["probes"][0], [[28, 0, 0], [28, 1, 1]])
            self.assertEqual(e["past"], [[0, 0, 0], [0, 1, 1], [3, 0, 0]])

    def test_target_isolation(self):
        with patch.object(task, "_device") as make:
            make.return_value.return_value = 1
            self.assertEqual(task.target(1, 6, 0, 0, 1), 1)
            make.assert_called_once_with(1, 6, 0, 0, 1, allow_target=True)
            make.return_value.assert_called_once_with(6, 1)
        for allow, query in ((False, (3, 1)), (True, (0, 1)), (True, (3, 0))):
            d = task._device(0, 3, 0, 0, 0, allow_target=allow)
            with self.assertRaises(ValueError):
                d(*query)

    def test_invalid_arguments(self):
        args = [0, 3, 1, 1, 1]
        for i, bad in ((0, 16), (0, -1), (1, 7), (1, 5.0), (2, True), (3, 2), (4, 4)):
            changed = args.copy()
            changed[i] = bad
            for fn in (task.episode, task.target):
                with self.assertRaises(ValueError):
                    fn(*changed)
        d = task._device(*args)
        for query in ((32, 0), (False, 1), (1, 2), (3, -1)):
            with self.assertRaises(ValueError):
                d(*query)
