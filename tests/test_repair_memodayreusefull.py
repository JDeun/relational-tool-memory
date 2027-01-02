"""Synthetic R9307 pair invalidation and R9308 efficiency thresholds."""

import unittest
from types import SimpleNamespace

import numpy as np
import rtm_repair_memodayreusefull_measure as m
from rtm_repair_memodayreusefull_score import rules

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None

eq = np.testing.assert_array_equal


def square():
    edges = np.array([[3, 2], [2, 0], [0, 1], [1, 3]], np.int64)
    return np.tile(edges, (64, 1, 1))


class PairTopology(unittest.TestCase):
    def test_seeded_swap_changes_two_diagonals_in_each_of_four_contexts(self):
        initial = square()
        old, new = m.panels(initial)
        eq(initial, square())
        eq(old, initial)
        chosen = np.random.default_rng(930701).permutation(16)[:4]
        for context in range(16):
            rows = slice(4 * context, 4 * context + 4)
            if context in chosen:
                eq(new[rows], np.tile([[3, 2], [2, 1], [1, 0], [0, 3]], (4, 1, 1)))
            else:
                eq(new[rows], old[rows])
        eq(m.dirty(old, new), np.sort(chosen))
        eq(m.dirty(new, old), np.sort(chosen))

    def test_invalidate_once_per_context_when_any_slot_changes(self):
        old = square()
        new = old.copy()
        new[[0, 1, 3, 63], 3, 1] = 0
        eq(m.dirty(old, new), [0, 15])

    def test_identity_changes_alone_reuse_the_same_pairs(self):
        eq(m.EVIDENCE, [0, 0, 1, 2, 0, 1, 2, 0])
        eq(m.TOPOLOGY, [0, 0, 0, 0, 1, 1, 1, 0])
        panels = m.panels(square())
        previous = None
        counts = []
        for k in m.TOPOLOGY:
            counts.append(len(m.dirty(previous, panels[k])))
            previous = panels[k].copy()
        eq(counts, [16, 0, 0, 0, 4, 0, 0, 4])


@unittest.skipIf(torch is None, "Requires torch")
class ReusableStates(unittest.TestCase):
    def test_partial_patch_matches_full_rebuild_and_restore(self):
        # Identity projections make the gated feed-forward block x * x.
        class SquareMLP:
            act_fn = gate_proj = up_proj = down_proj = torch.nn.Identity()

            def __call__(self, x):
                return x.square()

        block = SimpleNamespace(
            post_attention_layernorm=torch.nn.Identity(), mlp=SquareMLP()
        )
        x = torch.arange(64 * 4 * 2, dtype=torch.float32).reshape(64, 4, 2)
        weight = torch.tensor([[1.0, 3.0], [2.0, -1.0]])
        bias = torch.tensor([1.0, -2.0])
        build = m.build_reader(block, x, [(weight, bias)] * 4)
        original, changed = m.panels(square())
        all_rows = torch.arange(64)
        for arm in range(4):
            state, score = build(arm, all_rows, torch.from_numpy(original))
            cached = state.clone(), score.clone()
            for before, after in ((original, changed), (changed, original)):
                index = torch.from_numpy(after)
                if arm < 2:
                    contexts = m.dirty(before, after)
                    rows = torch.from_numpy(
                        (4 * contexts[:, None] + np.arange(4)).ravel()[::-1].copy()
                    )
                    patch = build(arm, rows, index)
                    for buffer, part in zip(cached, patch, strict=True):
                        buffer[:, rows] = part
                full = build(arm, all_rows, index)
                for buffer, recomputed in zip(cached, full, strict=True):
                    self.assertTrue(torch.equal(buffer, recomputed))
                # Direct paths keep all unique reports regardless of pair order.
                left = x[all_rows[:, None], index[:, :, 0]]
                right = x[all_rows[:, None], index[:, :, 1]]
                mean = (left + right) / 2
                expected = (
                    torch.stack((left, right)) * (1 + mean),
                    (mean + mean.square())[None],
                    x[None],
                    (x + x.square())[None],
                )[arm]
                self.assertTrue(torch.equal(cached[0], expected))
                for lang in (0, 1):
                    y = expected[:, lang::2] @ weight[lang] + bias[lang]
                    self.assertTrue(torch.equal(cached[1][:, lang::2], y))
            self.assertTrue(torch.equal(cached[0], state))
            self.assertTrue(torch.equal(cached[1], score))


class FullStateRules(unittest.TestCase):
    def setUp(self):
        self.elapsed = np.array([1000, 700, 300, 400, 800, 600, 950, 900], np.int64)
        self.correct = np.array([3123, 3200, 3123, 3123] * 2, np.int64)
        self.ci = np.array([[0.01, 0.3], [1.01, 1.4], [1.02, 1.3]])

    def check_flags(self, reduced, superior, stable=True):
        result = rules(stable, self.elapsed, self.correct, self.ci)
        self.assertEqual(bool(result["reduced"]), reduced)
        self.assertEqual(bool(result["superior"]), superior)

    def test_unstable_replay_disqualifies_both_claims(self):
        self.check_flags(False, False, stable=False)

    def test_exact_twenty_percent_and_one_nanosecond_neighbors(self):
        for ns in (799, 800, 801):
            with self.subTest(ns=ns):
                self.elapsed[4] = ns
                self.check_flags(ns <= 800, True)

    def test_saving_requires_positive_lower_limit(self):
        for low in (-0.01, 0.0, 0.001):
            with self.subTest(low=low):
                self.ci[0, 0] = low
                self.check_flags(low > 0, True)

    def test_each_direct_comparison_requires_strict_ratio_and_no_hit_loss(self):
        for arm in (6, 7):
            j = arm - 5
            with self.subTest(arm=arm):
                self.correct[arm] += 1
                self.check_flags(True, False)
                self.correct[arm] -= 1
                self.ci[j, 0] = 1
                self.check_flags(True, False)
                self.ci[j, 0] = np.nextafter(1.0, np.inf)
                self.check_flags(True, True)
