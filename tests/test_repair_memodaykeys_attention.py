"""Check the two-key replay against a small differentiable grouped attention."""

import unittest
from types import SimpleNamespace

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None
else:
    from rtm_repair_memodaykeys_attention import append_last
    from rtm_repair_memodaykeys_layer import mix


def eager(module, q, k, v, mask, *, scaling):
    """Compute grouped attention explicitly with a group and a local head axis."""
    grouped = q.unflatten(1, (module.groups, -1))
    scores = torch.einsum("bghtd,bgsd->bghts", grouped, k).flatten(1, 2) * scaling
    weights = (scores if mask is None else scores + mask).softmax(-1)
    out = torch.einsum(
        "bghts,bgsd->btghd", weights.unflatten(1, (module.groups, -1)), v
    )
    return out.flatten(2, 3), weights


@unittest.skipIf(torch is None, "Requires PyTorch")
class TestKeysAttention(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(8539)

        def sample(*shape):
            return torch.randn(
                *shape, dtype=torch.float64, generator=rng, requires_grad=True
            )

        self.tail = SimpleNamespace(groups=2, heads=6, dim=4, scale=0.37)
        self.q = sample(2, 6, 5, 4)
        self.k, self.v = sample(2, 2, 5, 4), sample(2, 2, 5, 4)
        self.keys, self.values = sample(2, 2, 2, 4), sample(2, 2, 2, 4)
        self.mask = torch.full((2, 1, 5, 5), -torch.inf, dtype=torch.float64).triu(1)
        # Include a forbidden key and a finite logit bias on the last query.
        self.mask[0, 0, -1, 1] = -torch.inf
        self.mask[1, 0, -1, 3] = -1.25
        self.base, self.weight = eager(
            self.tail, self.q, self.k, self.v, self.mask, scaling=self.tail.scale
        )
        self.sub = {
            "query": self.q[:, :, -1].flatten(1),
            "attended": self.base[:, -1].flatten(1),
        }

    def live(self, q, mask, keys=None, values=None):
        return append_last(
            eager,
            self.tail,
            q,
            self.k,
            self.v,
            mask,
            self.keys if keys is None else keys,
            self.values if values is None else values,
            scaling=self.tail.scale,
        )

    def replay(self, mode="joint"):
        return mix(self.tail, self.sub, self.keys, self.values, mode)

    def test_last_query_only_and_shared_cache(self):
        original = [x.detach().clone() for x in (self.k, self.v, self.mask)]
        (out, weights), mass = self.live(self.q, self.mask)
        self.assertEqual(weights.shape, (2, 6, 5, 7))
        self.assertTrue(torch.equal(out[:, :-1], self.base[:, :-1]))
        self.assertTrue(torch.equal(weights[:, :, :-1, :-2], self.weight[:, :, :-1]))
        self.assertFalse(weights[:, :, :-1, -2:].any())
        self.assertFalse(weights[0, :, -1, 1].any())
        self.assertTrue(torch.equal(mass, weights[:, :, -1, -2:]))
        torch.testing.assert_close(weights.sum(-1), torch.ones_like(weights[..., 0]))
        (last, row), short_mass = self.live(self.q[:, :, -1:], self.mask[..., -1:, :])
        torch.testing.assert_close(last, out[:, -1:])
        torch.testing.assert_close(row, weights[:, :, -1:])
        torch.testing.assert_close(short_mass, mass)
        for src, ref in zip((self.k, self.v, self.mask), original, strict=True):
            self.assertTrue(torch.equal(src, ref))

    def test_forward_equivalence_and_gradients(self):
        (edited, _), mass = self.live(self.q, self.mask)
        flat, replay_mass = self.replay()
        live_flat = edited[:, -1].flatten(1)
        torch.testing.assert_close(live_flat, flat)
        torch.testing.assert_close(mass, replay_mass[..., 1:])
        inputs = (self.q, self.k, self.v, self.keys, self.values)

        def gradient(out, w):
            return torch.autograd.grad(out.square().sum() + w[..., 0].sum(), inputs)

        for a, b in zip(
            gradient(live_flat, mass), gradient(flat, replay_mass[..., 1:]), strict=True
        ):
            torch.testing.assert_close(a, b, atol=1e-11, rtol=1e-10)
            self.assertTrue(a.isfinite().all())
            self.assertGreater(a.abs().sum().item(), 0)

    def test_swaps_and_unmasked_single_query(self):
        q = self.q[:, :, -1:]
        native, _ = eager(self.tail, q, self.k, self.v, None, scaling=self.tail.scale)
        self.sub["attended"] = native[:, -1].flatten(1)
        joint, mass = self.replay()
        for mode, keys in (("swapKV", self.keys.flip(2)), ("swapValues", self.keys)):
            (out, _), w = self.live(q, None, keys, self.values.flip(2))
            flat, replay_mass = self.replay(mode)
            torch.testing.assert_close(flat, out[:, -1].flatten(1))
            torch.testing.assert_close(w, replay_mass[..., 1:])
            if mode == "swapKV":
                torch.testing.assert_close(joint, flat)
                torch.testing.assert_close(w, mass[..., 1:].flip(-1))
            else:
                torch.testing.assert_close(replay_mass, mass)
                self.assertFalse(torch.allclose(flat, joint))

    def test_slot_masks_renormalize_and_block_gradients(self):
        _, joint = self.replay()
        for mode, removed in (("noEpisode", 0), ("noRelation", 1)):
            out, mass = self.replay(mode)
            expected = joint.clone()
            expected[..., removed + 1] = 0
            torch.testing.assert_close(mass, expected / expected.sum(-1, keepdim=True))
            for g in torch.autograd.grad(out.square().sum(), (self.keys, self.values)):
                self.assertFalse(g[:, :, removed].any())
                self.assertGreater(g[:, :, 1 - removed].abs().sum().item(), 0)

    def test_equal_keys_keep_total_memory_mass_half_prior_fixes_it(self):
        _, joint = self.replay()
        equal, eq = self.replay("equalKeys")
        half, prior = self.replay("halfPrior")
        torch.testing.assert_close(eq[..., 0], joint[..., 0])
        torch.testing.assert_close(eq[..., 1], eq[..., 2])
        torch.testing.assert_close(
            prior, prior.new_tensor([0.5, 0.25, 0.25]).expand_as(prior)
        )
        self.assertFalse(torch.allclose(equal, half))
        (out, _), w = self.live(self.q, self.mask, torch.zeros_like(self.keys))
        torch.testing.assert_close(half, out[:, -1].flatten(1))
        torch.testing.assert_close(prior[..., 1:], w)

    def test_invalid_slots_and_mode(self):
        with self.assertRaises(ValueError):
            self.live(self.q, self.mask, self.keys[:, :, :1], self.values[:, :, :1])
        with self.assertRaises(ValueError):
            self.replay("undefined")
