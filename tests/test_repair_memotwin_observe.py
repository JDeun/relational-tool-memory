import unittest
from unittest.mock import Mock

import numpy as np
from rtm_repair_memotwin_observe import observe


def _fixture():
    rng = np.random.default_rng(8332)
    source = {
        "kind": np.arange(256) % 8,
        "transport": rng.integers(2, size=256),
        "lane": rng.integers(2, size=256),
    }
    rows = 128 + rng.permutation(128)
    states = rng.random((128, 8)).argsort(axis=1)
    a, c = rng.integers(2, size=(2, 128, 8))
    bits = np.zeros((256, 8, 5), dtype=int)
    bits[128:] = np.stack(
        (a, a ^ (states >> 1 & 1), c, c ^ (states & 1), states >> 2), -1
    )
    choice = np.arange(128) % 8
    follow = (choice[:, None] + [1, 3]) % 8
    return (source, {"bits": bits}, rows, choice, follow), states


class TwinObserveTests(unittest.TestCase):
    def test_sequential_exactly_one_branch_and_display_masks(self):
        args, states = _fixture()
        source, v, rows, choice, follow = args
        first = np.arange(128) % 2
        selected = follow[np.arange(128), first]
        unused = follow[np.arange(128), 1 - first]
        seen = []

        def respond(kind, receipt, transport, lane):
            step, i = divmod(len(seen), 128)
            self.assertLess(step, 2)
            row = rows[i]
            self.assertEqual(kind, source["kind"][row])
            self.assertEqual(transport, source["transport"][row])
            self.assertEqual(lane, source["lane"][row])
            state = choice[i] if step == 0 else selected[i]
            expected = v["bits"][128 + i, states[i] == state][0]
            np.testing.assert_array_equal(receipt, expected)
            seen.append(state)
            return int(first[i] ^ step)

        result = observe(*args, caller=respond)
        self.assertEqual(len(seen), 256)
        np.testing.assert_array_equal(result["reply"], first)
        np.testing.assert_array_equal(result["second"], 1 - first)
        keep = states != choice[:, None]
        np.testing.assert_array_equal(result["keep"], keep)
        np.testing.assert_array_equal(
            result["remain"], keep & (states != selected[:, None])
        )
        self.assertTrue(result["remain"][states == unused[:, None]].all())

    def test_first_stage_failure_prevents_follow_up(self):
        args, _ = _fixture()
        caller = Mock(side_effect=[0] * 127 + [2])
        with self.assertRaises(ValueError):
            observe(*args, caller=caller)
        self.assertEqual(caller.call_count, 128)

    def test_invalid_plan_rejected_before_any_calls(self):
        for case in ("row", "first", "follow", "repeat", "duplicate"):
            args, _ = _fixture()
            _, v, rows, choice, follow = args
            if case == "row":
                rows[0] = -1
            elif case == "first":
                choice[0] = 8
            elif case == "follow":
                follow[1, 0] = -1
            elif case == "repeat":
                follow[1, 1] = choice[1]
            else:
                v["bits"][-1, 1] = v["bits"][-1, 0]
            caller = Mock()
            with self.subTest(case=case):
                with self.assertRaises(ValueError):
                    observe(*args, caller=caller)
                caller.assert_not_called()
