"""Selection invariants without a GPU or future tool answers."""

from unittest import TestCase, main

import numpy as np
import rtm_selection_trial as experiment
import torch


class SelectionChecks(TestCase):
    def test_nuisance_permutation(self):
        x = torch.rand(256, 16, generator=torch.Generator().manual_seed(77201), dtype=torch.float64)
        x = x / x.sum(1, keepdim=True)
        tests = [{"row": [j % 4, row, 0.5]} for j, row in enumerate(x.tolist())]
        q = experiment.queries(tests)
        self.assertEqual(len(q), 512)
        self.assertEqual(q[:256], [case["row"] for case in tests])
        isolated = torch.tensor([row[1] for row in q[256:]], dtype=torch.float64)
        self.assertTrue(torch.equal(isolated.reshape(-1, 4, 4)[:, 0], isolated.reshape(-1, 4, 4)[:, 3]))
        for reply in (0, 1):
            for raw, subset in zip(x, isolated, strict=True):
                self.assertAlmostEqual(
                    float(experiment.joint.delayed.conditional(raw)[reply]),
                    float(experiment.joint.delayed.conditional(subset)[reply]),
                    places=12,
                )

    def test_matched_context_targets(self):
        x = torch.randn(1024, 16, generator=torch.Generator().manual_seed(77301), dtype=torch.float64)
        ctx = torch.arange(1024) % 4
        table = torch.tensor([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6], [0.7, 0.8]], dtype=torch.float64)
        train = table[ctx[:768]]
        reply = (torch.arange(256) // 4) % 2
        got = experiment.selected.predict(x, ctx, train, reply, 768)
        np.testing.assert_allclose(got, table[ctx[768:], reply].numpy(), atol=1e-12, rtol=0)

    def test_no_cross_row_contamination(self):
        rng = torch.Generator().manual_seed(77302)
        x = torch.randn(1024, 16, generator=rng, dtype=torch.float64)
        ctx = torch.arange(1024) % 4
        train = torch.rand(768, 2, generator=rng, dtype=torch.float64)
        reply = (torch.arange(256) // 4) % 2
        predict = experiment.selected.predict
        old = predict(x, ctx, train, reply, 768)
        x[-1] *= -10
        updated = predict(x, ctx, train, reply, 768)
        np.testing.assert_array_equal(updated[:-1], old[:-1])
        reply[-1] = 1 - reply[-1]
        np.testing.assert_array_equal(predict(x, ctx, train, reply, 768)[:-1], old[:-1])


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
