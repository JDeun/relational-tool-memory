"""CPU checks for chunked trust caches, including storage and exact rollback."""

import unittest

import numpy as np
import test_repair_memodaypolyhistory as poly
from test_repair_memodayconfidencepair import torch

if torch is not None:
    from rtm_repair_memodaychunktrust_layer import Reader


class ChunkTrust(unittest.TestCase):
    def test_saved(self):
        from rtm_repair_memodaychunktrust_qwen import read

        self.assertTrue(read(9448)["reproduced"])


@unittest.skipUnless(torch is not None, "Requires torch")
class ChunkTrustReader(unittest.TestCase):
    def setUp(self):
        self.fixture = poly.PolyHistoryReader()
        self.fixture.setUp()
        self.p = torch.linspace(0, 1, 32)

    def readers(self):
        f = self.fixture
        for gemma, block in enumerate(f.blocks):
            yield gemma, Reader(block, {"x": f.x}, f.heads, f.index, gemma)

    def test_full_states_and_language_scores(self):
        # The reference expands both institutions and recomputes the two
        # factors from the original reports, without using cached products.
        with torch.inference_mode():
            for gemma, reader in self.readers():
                block = self.fixture.blocks[gemma]
                reference = self.fixture.reference(block, gemma, self.p)
                for arm, source in enumerate((0, 0, 0, 0, 2, 3, 3, 3)):
                    with self.subTest(gemma=gemma, arm=arm):
                        state, score = reader.read(arm, reader.prepare(arm), self.p)
                        target = reference[source]
                        self.assertTrue(state.is_contiguous())
                        torch.testing.assert_close(state, target, atol=1e-5, rtol=0)
                        key = {0: "inside", 2: "avgX", 3: "avgZ"}[source]
                        rows = target.reshape(128, 4, 7).numpy()
                        expected = poly.predict(rows, self.fixture.heads, key)
                        self.assertEqual(score.dtype, torch.float32)
                        np.testing.assert_allclose(
                            score.numpy(), expected.reshape(32, 16), rtol=0, atol=1e-5
                        )

    def test_chunk_bounds_and_independent_storage(self):
        def record(rows):
            def capture(module, args):
                rows.append(args[0].shape[0])

            return capture

        with torch.inference_mode():
            for gemma, reader in self.readers():
                # Keep all caches live so the allocator cannot recycle an address.
                retained = []
                pointers = {reader.x.untyped_storage().data_ptr()}
                for arm, size in enumerate((256, 256, 128, 64, 0, 256, 128, 64)):
                    with self.subTest(gemma=gemma, arm=arm):
                        gate, up = [], []
                        with (
                            reader.mlp.gate_proj.register_forward_pre_hook(
                                record(gate)
                            ),
                            reader.mlp.up_proj.register_forward_pre_hook(record(up)),
                        ):
                            cache = reader.prepare(arm)
                            reader.read(arm, cache, self.p)
                        rows = [size] * (256 // size) if size else []
                        self.assertEqual(gate, rows)
                        self.assertEqual(up, rows)
                        self.assertEqual(len(cache), (2, 2, 2, 2, 0, 1, 1, 1)[arm])
                        for item in cache:
                            storage = item.untyped_storage()
                            self.assertEqual(item.shape, (256, 7))
                            self.assertEqual(storage.nbytes(), 256 * 7 * 4)
                            self.assertNotIn(storage.data_ptr(), pointers)
                            pointers.add(storage.data_ptr())
                        retained.extend(cache)

    def test_exact_rollback_after_one_address_changes(self):
        edited = self.p.clone()
        edited[19] = 0.125
        with torch.inference_mode():
            for gemma, reader in self.readers():
                for arm in range(8):
                    with self.subTest(gemma=gemma, arm=arm):
                        cache = reader.prepare(arm)
                        saved = [a.clone() for a in cache]
                        initial = reader.read(arm, cache, self.p)
                        changed = reader.read(arm, cache, edited)
                        for before, after in zip(initial, changed, strict=True):
                            rows = (before != after).reshape(32, -1).any(1)
                            self.assertTrue(torch.equal(rows, torch.arange(32) == 19))
                            after.fill_(float("nan"))
                        restored = reader.read(arm, cache, self.p)
                        for before, after in zip(initial, restored, strict=True):
                            self.assertTrue(torch.equal(before, after))
                        for before, after in zip(saved, cache, strict=True):
                            self.assertTrue(torch.equal(before, after))

    def test_invalid_selectors(self):
        with torch.inference_mode():
            for _, reader in self.readers():
                for arm in (-1, 8):
                    with self.assertRaises(ValueError):
                        reader.prepare(arm)
                    with self.assertRaises(ValueError):
                        reader.read(arm, (), self.p)
