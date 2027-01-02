import io
import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_ci_direct as direct
import torch


class DirectControls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(103)
        cls.x = rng.uniform(-1, 1, size=(90, 2, 8))
        cls.y = rng.integers(3, size=len(cls.x))
        cls.z = rng.uniform(-1, 1, size=(7, 2, 8))
        cls.recent = rng.integers(3, size=(len(cls.z), 4))
        cls.trained = direct.fit(cls.x, cls.y)

    def test_reproducible_batches_fit_and_restored_torch_state(self):
        threads = torch.get_num_threads()
        rng = torch.get_rng_state().clone()
        again = direct.fit(self.x, self.y)
        self.assertEqual(threads, torch.get_num_threads())
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        np.testing.assert_array_equal(again["parameters"], [51, 243])
        self.assertEqual(again["history"].shape, (3, 2, 96, 2))
        self.assertTrue((again["seconds"] >= 0).all())
        for i in range(3):
            expected = np.random.default_rng(572900 + i).integers(90, size=(96, 64))
            np.testing.assert_array_equal(again["order"][i], expected)
        for key in self.trained.keys() - {"seconds"}:
            np.testing.assert_array_equal(again[key], self.trained[key])

    def test_seeded_initial_loss_and_preclip_norm(self):
        x = torch.from_numpy(self.x.reshape(len(self.x), 16))
        y = torch.from_numpy(self.y)
        with torch.random.fork_rng(devices=[]):
            for i in range(3):
                batch = self.trained["order"][i, 0]
                for j in range(2):
                    torch.random.default_generator.manual_seed(570300 + i)
                    if j == 0:
                        model = torch.nn.Linear(16, 3, dtype=torch.float64)
                    else:
                        model = torch.nn.Sequential(
                            torch.nn.Linear(16, 12, dtype=torch.float64),
                            torch.nn.Tanh(),
                            torch.nn.Linear(12, 3, dtype=torch.float64),
                        )
                    loss = torch.nn.functional.cross_entropy(model(x[batch]), y[batch])
                    loss.backward()
                    norm = (
                        sum(float(p.grad.square().sum()) for p in model.parameters())
                        ** 0.5
                    )
                    np.testing.assert_allclose(
                        self.trained["history"][i, j, 0],
                        [loss.item(), norm],
                        atol=1e-14,
                        rtol=0,
                    )

    def test_pickle_free_replay_and_timing_independence(self):
        scores = direct.predict(self.trained, self.x, self.y, self.z, self.recent)
        self.assertEqual(scores.shape, (7, 3, 7, 3))
        np.testing.assert_allclose(scores.sum(axis=-1), 1, atol=1e-14)
        np.testing.assert_array_equal(scores[:, 0, :5], scores[:, 2, :5])
        self.assertTrue(np.any(scores[:, 0, 5:] != scores[:, 1, 5:]))
        weights = {
            k: v for k, v in self.trained.items() if k.startswith(("linear_", "mlp_"))
        }
        buf = io.BytesIO()
        np.savez(buf, **weights)
        buf.seek(0)
        with np.load(buf, allow_pickle=False) as saved:
            replay = direct.predict(saved, self.x, self.y, self.z, self.recent)
        np.testing.assert_array_equal(replay, scores)
        for i in range(3):

            def affine(t, w, b, i=i):
                return torch.nn.functional.linear(
                    t, torch.from_numpy(weights[w][i]), torch.from_numpy(weights[b][i])
                )

            z = torch.from_numpy(self.z.reshape(-1, 16))
            linear = affine(z, "linear_w", "linear_b")
            h = affine(z, "mlp_w1", "mlp_b1").tanh()
            mlp = affine(h, "mlp_w2", "mlp_b2")
            truth = torch.stack((linear, mlp), dim=1).softmax(dim=-1).numpy()
            np.testing.assert_allclose(replay[:, i, 5:], truth, atol=1e-14, rtol=0)

    def test_laplace_and_chronological_tie_break(self):
        x = np.zeros((80, 2, 8))
        y = np.repeat([0, 1, 2], [16, 48, 16])
        z = np.zeros((1, 2, 8))
        recent = np.array([[2, 0, 2, 2]])
        p = direct.predict(self.trained, x, y, z, recent)[0, 0]
        expected = np.array(
            [[17, 49, 17], [2, 1, 4], [17, 1, 1], [17, 49, 1], [17, 49, 1]]
        )
        np.testing.assert_allclose(
            p[:5], expected / expected.sum(axis=1, keepdims=True)
        )
        # The first sixteen exact matches still put finite mass on each class
        # even when all remaining rows have positive distance.
        x[16:, 0, 0] = 1
        p = direct.predict(self.trained, x, y, z, recent)[0, 0]
        np.testing.assert_allclose(p[4], np.array([65, 1, 1]) / 67)

    def test_kernel_matches_scalar_reference(self):
        p = direct.predict(self.trained, self.x, self.y, self.z, self.recent)
        for j, query in enumerate(self.z):
            distances = [np.linalg.norm(x - query) for x in self.x]
            indices = sorted(range(len(self.x)), key=distances.__getitem__)[:64]
            weights = np.exp(
                -np.square(np.array(distances)[indices]) / distances[indices[15]] ** 2
            )
            weights *= 64 / sum(weights)
            freq = np.bincount(self.y[indices], weights=weights, minlength=3)
            np.testing.assert_allclose(p[j, 0, 4], (freq + 1) / 67, atol=1e-14, rtol=0)

    def test_shape_label_and_alignment_guards(self):
        with self.assertRaises(ValueError):
            direct.fit(self.x, self.y + 3)
        for x, y, z, recent in [
            (self.x[:63], self.y[:63], self.z, self.recent),
            (self.x, self.y[:-1], self.z, self.recent),
            (self.x, self.y, self.z.astype(np.float32), self.recent),
            (self.x, self.y, self.z + np.nan, self.recent),
            (self.x, self.y, self.z, self.recent[:, :3]),
            (self.x, self.y, self.z, self.recent + 3),
        ]:
            with self.assertRaises(ValueError):
                direct.predict(self.trained, x, y, z, recent)
