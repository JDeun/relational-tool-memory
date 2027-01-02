"""R5519. Hindsight ceilings only. All selectors in this file may see outcomes."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_confirmation_retain as r
import torch

from research.runtime.rtm_protected_proposal import project_revision

REG = "0e2401db758bd0552cb58fe570eecee39114f9ff"
LOCK = "2780829ebeba049e5690e8e038f5f003fcf3b9a8d1832148fcdc5d898420721e"
DEST = r.source.ROOT / "rtm-autoresearch-5519-confirmation-switch-bound.json"
POINT = (
    "rawOff",
    "rawHidden",
    "withoutHidden",
    "seven",
    "withReference",
    "withFirst",
    "safeInterval",
)
GROUP = ("path", "rewrite", "request")
NAMES = (*r.NAMES, *POINT, *GROUP)
GOAL = 39.24562571581676e-6


def pointwise(arms, c, p, u, v, y):
    if arms.shape != (7, *c.shape) or not np.isin(y, [0, 1]).all():
        raise ValueError("Expected seven predictions and binary labels")

    def closest(a):
        return np.where(y, a.max(axis=0), a.min(axis=0))

    seven = closest(arms)
    ref = closest(np.stack((seven, c)))
    first = closest(np.stack((ref, np.broadcast_to(p, c.shape))))
    safe = project_revision(c, y, u, v)
    ans = np.stack(
        [
            closest(arms[[5, 6]]),
            closest(arms[[5, 0]]),
            closest(arms[1:]),
            seven,
            ref,
            first,
            safe,
        ]
    )
    loss = (ans - y) ** 2
    for small, big in [(0, 2), (1, 3), (2, 3), (3, 4), (4, 5), (4, 6)]:
        if (loss[big] > loss[small] + 1e-12).any():
            raise ValueError("Inconsistent inclusion")
    return ans


def best_mix(a, b, y, w, key):
    """Minimize the weighted square loss within each observed path segment."""
    if (
        w.shape != a.shape
        or b.shape != a.shape
        or key.shape != a.shape
        or y.shape != a.shape
        or not np.issubdtype(key.dtype, np.integer)
        or (key < 0).any()
        or not (np.isfinite(w) & (w >= 0)).all()
    ):
        raise ValueError("Mismatched groups or invalid mass")
    z = b - a
    num = np.bincount(key, weights=w * z * (y - a))
    den = np.bincount(key, weights=w * z * z)
    rate = np.divide(num, den, out=np.zeros_like(num), where=den > 0).clip(0, 1)
    return a + z * rate[key]


def grouped(a, b, y, w, paths, active):
    if not np.isin(active, [0, 1]).all():
        raise ValueError("Expected a binary rewrite indicator")
    out = np.empty((*w.shape, 3))
    for e in range(len(w)):
        for j, (x, z) in enumerate(zip(a, b, strict=True)):
            mass = w[e, j]
            path = best_mix(x, z, y, mass, paths)
            revised = best_mix(x, z, y, mass, 2 * paths + active)
            per = best_mix(x, z, y, mass, np.arange(y.size))
            result = np.stack((path, revised, per), -1)
            losses = mass @ ((result - y[:, None]) ** 2)
            if (np.diff(losses) > 1e-12).any():
                raise ValueError("Refinement increased path loss")
            out[e, j] = result
    return out


class Study:
    def __init__(self, new, z, locks, ws, beta):
        self.new, self.z, self.locks, self.ws, self.beta = new, z, locks, ws, beta
        self.seen = np.zeros((4, 2), int)
        self.out = np.zeros((4, 2, 2, 20, len(NAMES)))

    def __call__(self, i, t, d, lab, streams, heads, values):
        h, b, k = d["index"]
        p = d["first"]
        u, v = values[:, 1, t][:, h, b, k]
        y = lab["y"][h, k].astype(float)
        sel = r.base.src.side.groups(d, lab)
        paths = np.ravel_multi_index((h, b), (256, 9))
        active = r.base.prev.current(
            self.z[f"index{i}"], self.z[f"gate{i}"], self.z[f"steps{i}"], t, d
        )[-1]
        if t == 0:
            self.signals = r.wide.panel(4 * self.new + i, self.z, self.locks, self.ws)
        beta = torch.from_numpy(self.beta.mean(0) if self.new else self.beta[i])
        it = r.designs(self.z, i, t, d, values, self.signals)
        for seed, (q, w, c, _) in enumerate(r.old.proposals(heads, streams)):
            self.seen[i, t] += 1
            pred = np.stack(
                [
                    project_revision(c, r.old.old.minimax_revision(q, x, u, v), u, v)
                    for x in r.predictions(it, seed, q, beta)
                ]
            )
            bounds = pointwise(pred, c, p, u, v, y)
            single = np.concatenate((pred, bounds))
            gain = (single - p) * (2 * y - p - single)
            self.out[i, t, :, :, :-3] += sel @ np.einsum("urn,lrn->unl", w, gain)
            mix = grouped(pred[5], pred[0], y, w, paths, active)
            lift = (mix - p[:, None]) * (2 * y[:, None] - p[:, None] - mix)
            self.out[i, t, :, :, -3:] += sel @ np.einsum("urn,urnl->unl", w, lift)
        assert next(it, None) is None

    def finish(self, labs, ref):
        assert (self.seen == 5).all()
        den = sum(l["windows"].reshape(6, 2, -1).sum(-1).T for l in labs)
        n = len(NAMES)
        blocks = self.out[..., :8, :].reshape(4, 2, 2, 2, 4, n).transpose(
            0, 3, 1, 2, 4, 5
        ) / (32 * 64)
        guards = (
            self.out[..., 8:, :].sum(0).reshape(2, 2, 2, 6, n).transpose(2, 0, 1, 3, 4)
            / den[:, None, None, :, None]
        )
        env = blocks.mean((0, 2, 3, 4))
        means = env.mean(0)
        np.testing.assert_allclose(
            env, guards[:, :, :, 0].mean((1, 2)), atol=1e-12, rtol=0
        )
        harm = (guards[:, :, :, 1:] < -1e-12).sum((0, 1, 2, 3))
        errors = {}
        for name, x in (("blocks", blocks), ("guards", guards)):
            target = np.asarray(ref[name])[..., 0]
            errors[name] = [
                float(np.abs(x[..., :7] - target).max()),
                float(np.abs(x[..., 8] - x[..., -1]).max()),
            ]
            assert max(errors[name]) < 1e-12
        assert (np.diff(blocks[..., -3:], axis=-1) >= -1e-12).all()
        return {
            "means": means.tolist(),
            "harm": harm.tolist(),
            "byEnvironment": env.tolist(),
            "blocks": blocks.tolist(),
            "guards": guards.tolist(),
            "errors": errors,
            "hiddenRoom": float(means[10] - means[9]),
            "pointwiseExcluded": ((means[7:14] <= GOAL) | (harm[7:14] > 0)).tolist(),
        }


@torch.no_grad()
def report(root):
    assert r.source.sha(r.DEST) == LOCK
    ref = json.loads(r.DEST.read_text())
    assert tuple(ref["names"]) == r.NAMES
    assert ref["files"] == [r.source.sha(r.hidden.path(j)) for j in range(8)]
    locks, ws = r.hidden.weights()
    beta = np.array(ref["beta"])
    np.testing.assert_array_equal(beta.mean(0), ref["betaTransfer"])
    results = {}
    for new, name in enumerate(("R5264", "R5473")):
        path = r.source.ROOT / r.pool.fixed.transfer.INPUT if new else r.source.DEST
        assert r.source.sha(path) == r.hidden.LOCKS[new][0]
        with np.load(path) as z:
            test = Study(new, z, locks, ws, beta)
            labs, _ = r.pool.replay(new, root, r.source.ROOT, test)
            results[name] = test.finish(labs, ref[name])
    return {
        "run": 5519,
        "registration": REG,
        "source": LOCK,
        "hindsightOnly": True,
        "names": NAMES,
        "pointwise": POINT,
        "threshold": GOAL,
        "axes": {
            "blocks": "panel environment schedule error family name",
            "guards": "environment schedule error window name",
        },
        "windows": ref["windows"],
        **results,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    torch.set_num_threads(1)
    result = report(parser.parse_args().root)
    r.pool.prev.cache.write(DEST, result)
