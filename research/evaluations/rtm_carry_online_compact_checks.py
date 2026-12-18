"""Check linear-memory updates against explicit dense independence projections."""

import unittest

import numpy as np
import rtm_carry_online_compact as run
import torch


def dense(args, slots, received, verified, forget):
    first, rule, rows, steps, hazards = args
    wait = run.exact.START[:, None] * first
    fixed = np.zeros_like(wait)
    z = np.zeros((5, 2, 4, len(first), len(rule)))
    log = 0.0
    out = []
    for t, (obs, base, point, _) in enumerate(rows):
        obs, base = obs.numpy(), base.numpy()
        mask = np.ones((5, 16))
        if t in steps:
            j = steps.tolist().index(t)
            if j:
                wait, fixed, z = (
                    np.einsum("ij,i...->j...", run.exact.TRANSITION, x)
                    for x in (wait, fixed, z)
                )
            orig = int(received[j]) ^ run.exact.ERROR
            order = [point] + [
                x for x in run.exact.tree.trial.trial.POINTS if x != point
            ]
            mask = run.exact.REPLY[order[slots[j]] - 1][orig]
            if verified and verified[0] == j:
                mask = mask * (orig == verified[1])[:, None]
        den = z.sum((-1, -2), keepdims=True)
        z = z.sum(-2, keepdims=True) * z.sum(-1, keepdims=True) / np.where(den, den, 1)

        def evidence(
            selection, mask=mask, obs=obs, base=base, z=z, wait=wait, fixed=fixed
        ):
            norm = mask[:, selection] @ obs[:, selection].T
            alt = mask[:, selection] @ base[:, selection].T
            joint = z.copy()
            joint[:, 0] *= norm[:, None, None, :]
            joint[:, 1] *= alt[:, None, :, None] * obs.sum(-1)
            return wait * norm, fixed * norm, joint

        hit = sum(v.sum() for v in evidence(slice(1, None, 2)))
        wait, fixed, z = evidence(slice(None))
        total = wait.sum() + fixed.sum() + z.sum()
        log += np.log(total)
        out.append((log, hit / total))
        if t + 1 == len(rows):
            break
        wait /= total
        fixed /= total
        z /= total
        gone = 0.25 * z[:, :, -1].sum((1, 3))
        fixed += gone.sum(-1, keepdims=True) * rule if forget else gone
        new = 0.75 * z
        new[:, :, 1:] += 0.25 * z[:, :, :-1]
        new[:, :, 0] += hazards[t, :, None, None] * wait[:, None, :, None] * rule
        z = new
        wait *= 1 - hazards[t].sum()
    return np.array(out).T


class CompactTrust(unittest.TestCase):
    def test_projection(self):
        rng = np.random.default_rng(2080)
        steps = np.arange(0, 64, 4)
        slots = rng.integers(3, size=len(steps))
        received = rng.integers(2, size=len(steps))
        rows = [
            (*torch.from_numpy(rng.random((2, 4, 16)) / 20), 1 + i % 3, 0)
            for i in range(64)
        ]
        args = (
            np.array([0.1, 0.3, 0.4, 0.2]),
            np.array([0.5, 0.2, 0.2, 0.1]),
            rows,
            steps,
            rng.uniform(0, 0.1, (63, 2)),
        )
        for verified in (None, (1, 0), (1, 1)):
            for forget in (False, True):
                p, n = run.compact(args, slots, received, verified, forget=forget)
                truth = dense(args, slots, received, verified, forget)
                np.testing.assert_allclose(p, truth, rtol=0, atol=1e-10)
                self.assertEqual(n, 5 * 18 * 4 * 8)

    def test_no_changes(self):
        row = torch.ones((2, 16), dtype=torch.float64) / 16
        args = (
            np.array([0.1, 0.9]),
            np.array([0.8, 0.2]),
            [(row, row, 1, 0)] * 64,
            np.arange(64),
            np.zeros((63, 2)),
        )
        slots = np.zeros(64, int)
        read = np.arange(64) % 2
        p, _ = run.compact(args, slots, read)
        q, _ = run.compact(args, slots, read, forget=True)
        truth, _ = run.exact.filter_path(args, slots, read)
        np.testing.assert_array_equal(p, q)
        np.testing.assert_allclose(p, truth, atol=1e-12, rtol=0)
