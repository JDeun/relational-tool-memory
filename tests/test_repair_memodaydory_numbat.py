import unittest
from types import SimpleNamespace
from unittest.mock import patch

import rtm_repair_memodaydory_numbat as n
import torch

l = n.l


def cache(state):
    return l.g.cache.Cache(state[:, None, None], state[:, None, None, None])


def scores(word):
    return torch.stack((1 - word, word), 1)


def frame(state, choice):
    zero = torch.zeros_like(state)
    key = zero[:, None, None, None]
    return l.a.Frame(
        zero,
        zero,
        key,
        zero[:, None],
        zero[:, None],
        key,
        key,
        cache(state),
        scores(choice),
        None,
    )


def prior():
    zero = torch.zeros(3, dtype=torch.float64)
    ids = torch.zeros(3, 7, dtype=torch.long)
    frames = [frame(zero, zero) for _ in range(7)]
    return l.Trace(ids, ids.clone(), frames, [(f.cache,) * 3 for f in frames])


class GreedyRepair(unittest.TestCase):
    def mock_repair(self, site):
        original = prior()
        calls = []

        def step(stack, prev, word, site, effect, direct):
            calls.append(word.tolist())
            state = prev[-1].state.flatten() + word
            choice = torch.zeros_like(state)
            if effect is not None:
                if site == 2:
                    state = state + effect
                else:
                    choice = effect
            f = frame(state, choice)
            return (*prev[:-1], f.cache), f

        def emit(net, layer, x, u, q, state, counter):
            return scores(state.flatten())

        with (
            patch.object(l, "initial", return_value=original.caches[0]),
            patch.object(l, "step", side_effect=step),
            patch.object(l, "logits", side_effect=lambda s, h: h),
            patch.object(l.g, "emit", side_effect=emit),
        ):
            result, used = n.repair(
                SimpleNamespace(nets=(None,)),
                original,
                site,
                torch.tensor([0, 1, 0], dtype=torch.float64),
            )
        self.assertFalse(original.ids.any())
        self.assertFalse(original.caches[-1][-1].state.any())
        self.assertTrue(torch.equal(result.ids[:, 1:], result.choices[:, :-1]))
        return result, used.tolist(), calls

    def test_late_split_updates_cache_before_regenerating(self):
        # Transport identity. Row 1 first differs at choice index 4. Its next
        # input adds one to the recovered state of one, not the old zero.
        result, used, calls = self.mock_repair(2)
        self.assertEqual(used, [3, 1, 3])
        self.assertEqual(result.choices[1].tolist(), [0, 0, 0, 0, 1, 0, 0])
        self.assertEqual(result.caches[-1][-1].state.flatten().tolist(), [0, 2, 0])
        self.assertEqual(calls, [[0, 0, 0]] * 4 + [[1], [0]])

    def test_early_split_never_rejoins(self):
        result, used, calls = self.mock_repair(4)
        self.assertEqual(used, [3, 0, 3])
        self.assertEqual(result.ids[1].tolist(), [0, 1, 0, 0, 0, 0, 0])
        self.assertEqual(calls[-3:], [[0], [0], [0]])
        self.assertEqual(result.caches[-1][-1].state.flatten().tolist(), [0, 1, 0])

    def test_reject_stale_prior(self):
        stale = prior()
        stale.choices[0, 0] = 1
        with self.assertRaises(ValueError):
            n.repair(None, stale, 2, None)
