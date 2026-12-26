"""Synthetic equivalence, routing and whole-tool exclusion checks."""

import unittest

import numpy as np

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    from rtm_repair_memodaydory_weave_basis import encode, fit
    from rtm_repair_memodaydory_weave_episode import build
    from rtm_repair_memodaydory_weave_net import Weave, no_states, subset, train


@unittest.skipIf(torch is None, "requires torch")
class WeaveNet(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        rng = np.random.default_rng(52112)
        self.h = rng.standard_normal((8, 6, 2, 2, 22), dtype=np.float32)
        self.y = torch.from_numpy(rng.random((8, 6, 2)) < 0.5)
        self.contexts = torch.tensor(
            [sorted(rng.choice(8, 6, replace=False).tolist()) for _ in range(8)]
        )
        self.t = 3
        self.params = {k: torch.from_numpy(v) for k, v in fit(self.h, self.t).items()}
        self.x = torch.from_numpy(self.h).double()
        self.x /= torch.linalg.vector_norm(self.x, dim=-1, keepdim=True)
        self.z = encode(self.x, self.params)
        self.episode = build(self.z, self.y, self.contexts)
        self.ambient = self.x.reshape(-1, 22), self.params
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(275)
            self.net = Weave().eval()

    def close(self, a, b):
        self.assertEqual(a.dtype, torch.float64)
        torch.testing.assert_close(a, b, rtol=1e-12, atol=1e-12)

    def same(self, a, b):
        self.assertEqual(a.shape, b.shape)
        self.assertTrue(
            torch.equal(
                a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
            )
        )

    def test_ambient_reduced_and_folded_after_query_change(self):
        with torch.no_grad():
            queries = []
            hook = self.net.query2.register_forward_pre_hook(
                lambda _, args: queries.append(args[0].clone())
            )
            try:
                full = self.net(self.episode, ambient=self.ambient)
            finally:
                hook.remove()
            reduced = self.net(self.episode)
            for key, value in reduced.items():
                self.close(value, full[key])
            self.close(full["score"], full["folded"])
            center = self.episode["keys"].mean(1)
            plain = self.episode["x"] - center
            self.close(queries[0], plain + full["delta1"])
            self.assertGreater((queries[0] - plain).abs().max().item(), 1e-6)
            state, frame = self.ambient
            for i in (1, 2):
                state = state + torch.einsum(
                    "nr,dr,r->nd", full[f"delta{i}"], frame["basis"], frame["scale"]
                )
                self.close(state, full[f"h{i}"])
            self.close(
                self.net.head(encode(state, frame) - center).squeeze(-1), full["folded"]
            )

    def test_attention_permutation_and_ablations(self):
        with torch.no_grad():
            result = self.net(self.episode)
            perm = torch.tensor([2, 4, 1, 0, 3])
            shuffled = {
                k: v if k == "x" else v[:, perm] for k, v in self.episode.items()
            }
            changed = self.net(shuffled)
            for k, v in result.items():
                self.close(changed[k], v[:, perm] if k in ("first", "second") else v)
            no_feedback = self.net(self.episode, feedback=False)
            no_first = self.net(self.episode, first=False)
            no_second = self.net(self.episode, second=False)
            neither = self.net(self.episode, first=False, second=False)
            self.assertFalse(no_first["delta1"].any())
            self.assertFalse(no_second["delta2"].any())
            self.close(no_feedback["second"], no_first["second"])
            self.close(no_feedback["delta2"], no_first["delta2"])
            self.close(result["delta1"], no_feedback["delta1"])
            self.assertGreater(
                (result["second"] - no_feedback["second"]).abs().max().item(), 1e-6
            )
            self.close(
                neither["score"],
                self.net.head(self.episode["x"] - self.episode["keys"].mean(1)).squeeze(
                    -1
                ),
            )
            for output in (
                no_feedback,
                no_first,
                no_second,
                neither,
                self.net(no_states(self.episode)),
            ):
                self.close(output["score"], output["folded"])

    def test_whole_tool_excluded_from_fit_and_train(self):
        other_h = self.h.copy()
        other_h[self.t] *= -3
        other_y = self.y.clone()
        other_y[self.t] = ~other_y[self.t]
        params = {k: torch.from_numpy(v) for k, v in fit(other_h, self.t).items()}
        for k, x in self.params.items():
            self.same(x, params[k])
        x = torch.from_numpy(other_h).double()
        x /= torch.linalg.vector_norm(x, dim=-1, keepdim=True)
        changed = build(encode(x, params), other_y, self.contexts)
        kept = (torch.arange(8) != self.t).repeat_interleave(24)
        for k, v in subset(self.episode, kept).items():
            self.same(v, changed[k][kept])
        for k in ("signs", "x", "keys", "opposite"):
            self.assertFalse(torch.equal(changed[k][~kept], self.episode[k][~kept]))
        first = train(self.episode, self.y, self.t, 1919)
        second = train(changed, other_y, self.t, 1919)
        for k, v in first.state_dict().items():
            self.same(v, second.state_dict()[k])

    def test_memory_edit_restores_states(self):
        with torch.no_grad():
            saved = self.ambient[0].clone()
            initial = self.net(self.episode, ambient=self.ambient)
            edit = build(self.z, self.y, self.contexts, edit=True)
            revised = self.net(edit, ambient=self.ambient)
            self.same(initial["first"], revised["first"])
            self.assertFalse(torch.equal(initial["h2"], revised["h2"]))
            self.assertFalse(torch.equal(initial["score"], revised["score"]))
            restored = self.net(
                build(self.z, self.y, self.contexts), ambient=self.ambient
            )
            self.same(self.ambient[0], saved)
            for k, v in initial.items():
                self.same(v, restored[k])
