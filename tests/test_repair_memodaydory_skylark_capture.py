"""SKYLARK hand cases with toy token rows and mocked evidence decoding."""

import io
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_skylark_capture as s
import torch


class Tiny:
    def __init__(self):
        self.calls = []
        self.w = {
            "model.embed_tokens.weight": torch.arange(32, dtype=torch.float32).reshape(
                8, 4
            )
            / 4
        }

    def layer(self, x, i):
        self.calls.append((i, len(x), x.size(1)))
        if i == 2:
            return x.cumsum(1)
        return x + 1


def hand():
    ids = torch.tensor([[1, 2, 4, 3, 5, 6, 7]] * 16 + [[1, 2, 3, 4, 5, 6, 0]])
    masks = torch.zeros(17, 3, 7, dtype=torch.bool)
    masks[::2, 0, 1:3] = True
    masks[::2, 1, 3:5] = True
    masks[1::2, 1, 1:3] = True
    masks[1::2, 0, 3:5] = True
    masks[:, 2, 5:] = True
    masks[-1, 2, -1] = False
    info = np.zeros((17, 2, 15), dtype=np.int64)
    info[:, 1, 0] = 1
    info[10:14, :, 0] = [1, 0]
    edit = np.ones((9, 2), dtype=np.bool_)
    roles = torch.from_numpy(info[8:, :, 0])
    tables = (torch.stack((roles, 1 - roles, roles, 1 - roles)), True)
    return ids, masks, (ids > 0).sum(1), info, edit, tables


def evidence():
    return {
        "tools": [0, 1, 1, 0],
        "events": [[0, 1], [1, 0]],
        "refs": [[10, 11], [11, 10]],
        "other": [4, 5],
    }


def decode(history):
    if history["other"] != [4, 5]:
        raise AssertionError("unrelated record")
    events = np.asarray(history["events"])
    np.testing.assert_array_equal(events + 10, history["refs"])
    table = np.zeros((4, 2, 15), dtype=np.int64)
    table[:, :, 0] = events[history["tools"]]
    return table


class Skylark(unittest.TestCase):
    def test_signed_gate_earliest_only(self):
        # B occurs first in the second row. A is selected on both rows.
        h0 = torch.tensor(
            [[[0.0, 0.0], [5.0, 2.0], [2.0, 6.0], [1.0, 3.0], [1.0, 4.0]]] * 2
        )
        edges = torch.tensor([[[1, 2], [3, 4]], [[3, 4], [1, 2]]])
        roles = torch.tensor([0, 0])
        changed = s.write(h0, edges, roles)
        delta = torch.tensor([3.0, -4.0])
        factor = 0.5 * torch.tanh(delta / (12.5 + 1e-5) ** 0.5)
        expected = h0.clone()
        expected[0, 2] *= 1 + factor
        expected[1, 2] *= 1 - factor
        torch.testing.assert_close(changed, expected)
        later = h0.clone()
        later[:, 3:] += 100
        self.assertTrue(s.d.same(s.write(later, edges, roles)[:, :3], changed[:, :3]))
        edges[0, 0, 1] = 1
        self.assertTrue(s.d.same(s.write(h0, edges, roles)[0], h0[0]))
        edges[1, 1, 1] = 3
        with self.assertRaises(ValueError):
            s.write(h0, edges, roles)

    def test_each_tool_and_mode_isolated(self):
        history = evidence()
        before = deepcopy(history)
        cases = []

        def inspect(item):
            cases.append(
                np.argwhere(np.array(item["events"]) != before["events"]).tolist()
            )
            return decode(item)

        with patch("rtm_repair_memodaydory_gudgeon_policy.memory", side_effect=inspect):
            roles, isolated = s.table_sequence(history)
        self.assertEqual(history, before)
        self.assertTrue(isolated)
        expected = [[]]
        for tool in (0, 1):
            for mode in (0, 1):
                expected.extend([[[tool, mode]], [], [[tool, mode]]])
        self.assertEqual(cases, expected)
        prior = torch.from_numpy(decode(history)[:, :, 0])
        self.assertTrue(s.d.matched(roles, (prior, 1 - prior, prior, 1 - prior)))

    def test_leak_to_other_tool_rejected(self):
        history = evidence()

        def faulty(item):
            x = decode(item)
            if item != history:
                x[1, 1, 0] ^= 1
            return x

        with (
            patch("rtm_repair_memodaydory_gudgeon_policy.memory", side_effect=faulty),
            self.assertRaises(ValueError),
        ):
            s.table_sequence(history)

    def test_batched_replay_and_cached_tail(self):
        args = hand()
        net = Tiny()
        log = io.StringIO()
        with redirect_stdout(log):
            cache, flags = s.panel(net, *args)
        self.assertEqual(
            log.getvalue().splitlines(), [f"completed prefix {i}" for i in range(3)]
        )
        self.assertEqual(set(flags), s.FLAGS)
        self.assertTrue(all(flags.values()))
        # Full baseline and A/B, plus four replays times two modes only once.
        for i in (1, 2):
            self.assertEqual(net.calls.count((i, 8, 7)), 14)
            self.assertEqual(net.calls.count((i, 1, 6)), 3)
        self.assertTrue(cache["edited"].all())
        self.assertTrue(cache["nonzero"].all())
        self.assertEqual(cache["cost"][-1].tolist(), [6, 6] * 3)
        np.testing.assert_array_equal(cache["fieldMask"], args[1].numpy())
        self.assertEqual(cache["fields"].shape, (4, 17, 3, 4))
        self.assertEqual(cache["plain1"].shape, (17, 3, 4))
        self.assertEqual(cache["mlp"].shape, (17, 2, 3, 4))
        roles = args[-1][0].numpy()
        for key, path in (("written", "written"), ("edit", "native")):
            for phase, name in enumerate(s.STEPS[1:], 1):
                expected = cache[path][8:][np.arange(9)[:, None], roles[phase]]
                np.testing.assert_array_equal(cache[key + name], expected)
        rows = np.arange(17)
        second = 1 - rows % 2
        np.testing.assert_array_equal(
            cache["written"][rows, 0, second], cache["written"][rows, 1, second]
        )
        self.assertFalse(
            np.array_equal(
                cache["native"][rows, 0, second], cache["native"][rows, 1, second]
            )
        )

    def test_changed_finish_does_not_prove_second_command_changed(self):
        class FinishOnly(Tiny):
            def layer(self, x, i):
                h = x + 1
                if i == 2:
                    h[:, 5:] += x[:, :3].sum(1, keepdim=True)
                return h

        with redirect_stdout(io.StringIO()):
            cache, flags = s.panel(FinishOnly(), *hand())
        self.assertTrue(flags["liveWriteChanged"])
        self.assertFalse(flags["liveStateChanged"])
        self.assertFalse(
            np.array_equal(cache["native"][:, 0, 2], cache["native"][:, 1, 2])
        )

    def test_guard_undo_and_edit_coverage(self):
        args = hand()
        args[-1][0][2, 1, 0] ^= 1
        with self.assertRaises(ValueError):
            s.panel(Tiny(), *args)
        args = hand()
        args[-2][0, 1] = False
        with self.assertRaises(ValueError):
            s.panel(Tiny(), *args)


if __name__ == "__main__":
    unittest.main()
