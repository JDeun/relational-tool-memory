"""Hand-sized PINTAIL checks with a deterministic causal toy network."""

import io
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_pintail_capture as p
import torch


class Tiny:
    def __init__(self):
        self.w = {
            "model.embed_tokens.weight": torch.arange(32, dtype=torch.float32).reshape(
                8, 4
            )
            / 8
        }
        self.calls = []

    def layer(self, x, i):
        self.calls.append((i, len(x), x.size(1)))
        if i == 1:
            return x.square() + 0.5
        if i == 2:
            return x.cumsum(1)
        return x + 1


def hand():
    ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7]] * 8 + [[1, 3, 4, 2, 5, 6, 0]])
    masks = torch.zeros(9, 3, 7, dtype=torch.bool)
    masks[:, 0, 3:5] = True
    masks[:, 1, 1:3] = True
    masks[:, 2, 5:] = True
    masks[-1, 2, 6] = False
    lengths = (ids > 0).sum(1)
    info = np.zeros((9, 2, 15), dtype=np.int64)
    info[:, 1, 0] = 1
    info[6, :, 0] = [1, 0]
    edits = np.array([[True, False], [True, False], [False, False], [True, False]])
    old = info[-4:].copy()
    new = old.copy()
    new[:, :, 0][edits] ^= 1
    return ids, masks, lengths, info, edits, [old, new, old.copy(), new.copy()]


class PintailCapture(unittest.TestCase):
    def test_unknown_uses_train_only_and_command_union(self):
        prompts = [
            "name | B go west | A go east | keep course",
            "다른 | A 검정 | B 하양 | 끝",
            "other | A go west | B 검정 | keep",
            "fresh | B go north | A east | go",
            "other | B go north | A 끝 | 끝",
            "other | B 검정 | A go other | keep course.",
        ]
        flags = p.unknown(prompts, 2)
        self.assertEqual(flags.dtype, np.bool_)
        self.assertEqual(
            flags.tolist(),
            [[False] * 3] * 3
            + [[False, True, True], [True, True, False], [True, False, True]],
        )
        with self.assertRaises(ValueError):
            p.unknown(prompts, 0)

    def test_all_field_means_and_costs(self):
        net = Tiny()
        args = hand()
        ids, masks, lengths, *_ = args
        log = io.StringIO()
        with redirect_stdout(log):
            cache, flags = p.panel(net, *args)
        self.assertEqual(
            log.getvalue().splitlines(), ["completed prefix 0", "completed prefix 1"]
        )
        self.assertEqual(set(flags), p.FLAGS)
        self.assertTrue(all(flags.values()))
        self.assertEqual(cache["plain1"].shape, (9, 3, 4))
        self.assertEqual(cache["mlp"].shape, (9, 2, 3, 4))
        self.assertEqual(cache["cost"][-1].tolist(), [6, 6] * 3)
        self.assertEqual(cache["cost"][0].tolist(), [7, 7] * 3)
        np.testing.assert_array_equal(cache["fieldMask"], masks.numpy())
        np.testing.assert_array_equal(cache["lengths"], lengths.numpy())
        # Two original paths, four forced writes, eight revision replays.
        for layer, n in ((0, 2), (1, 14), (2, 14), (3, 2), (4, 2)):
            self.assertEqual(sum(i == layer for i, _, _ in net.calls), n)
        self.assertEqual({(n, w) for _, n, w in net.calls}, {(8, 7), (1, 6)})
        for i in (0, 8):

            def read(h, i=i):
                return torch.stack([h[m].mean(0) for m in masks[i]]).numpy()

            emb = net.w["model.embed_tokens.weight"][ids[i]]
            h0 = emb + 1
            h1 = h0.square() + 0.5
            h2 = h1.cumsum(0)
            np.testing.assert_allclose(cache["plain1"][i], read(h1))
            for j, state in enumerate((emb, h0, h2, h2 + 2)):
                np.testing.assert_allclose(cache["fields"][j, i], read(state))
            for source, (start, end) in enumerate(((3, 4), (1, 2))):
                changed = h0.clone()
                delta = h0[start] - h0[end]
                changed[end] *= 1 + 0.5 * torch.tanh(
                    delta / (delta.square().mean() + 1e-5).sqrt()
                )
                mlp = changed.square() + 0.5
                for key, result in (
                    ("written", changed),
                    ("mlp", mlp),
                    ("native", mlp.cumsum(0)),
                ):
                    np.testing.assert_allclose(
                        cache[key][i, source], read(result), rtol=1e-6
                    )

    def test_two_depths_replayed_without_changing_other_mode(self):
        args = hand()
        *_, edited, tables = args
        with redirect_stdout(io.StringIO()):
            cache, flags = p.panel(Tiny(), *args)
        self.assertTrue(all(flags.values()))
        for base, key in (("written", "written"), ("native", "edit")):
            values = cache[base][-4:]
            for stage, table in zip(("New", "Undo", "Again"), tables[1:], strict=True):
                observed = cache[key + stage]
                self.assertEqual(observed.shape, (4, 2, 3, 4))
                expected = values[np.arange(4)[:, None], table[:, :, 0]]
                np.testing.assert_array_equal(observed, expected)
            before = cache[key + "Undo"]
            after = cache[key + "New"]
            np.testing.assert_array_equal(before[~edited], after[~edited])
            self.assertFalse(np.array_equal(before[edited], after[edited]))

    def test_a_corrupt_replay_fails_at_either_depth(self):
        original = p.verify_batch
        for depth in (0, 1):

            def corrupt(*args, depth=depth):
                live, proof = original(*args)
                live[depth, 2, 0, 0, 0] += 1
                return live, proof

            with (
                patch.object(p, "verify_batch", corrupt),
                redirect_stdout(io.StringIO()),
            ):
                _, flags = p.panel(Tiny(), *hand())
            self.assertFalse(flags["restoredStates"])

    def test_no_propagation_or_invalid_padding(self):
        class Pointwise(Tiny):
            def layer(self, x, i):
                return x + 1

        args = hand()
        with redirect_stdout(io.StringIO()):
            _, proof = p.panel(Pointwise(), *args)
        self.assertTrue(proof["liveWriteChanged"])
        self.assertFalse(proof["liveStateChanged"])
        args[1][-1, 2, 6] = True
        with self.assertRaises(ValueError):
            p.panel(Tiny(), *args)


if __name__ == "__main__":
    unittest.main()
