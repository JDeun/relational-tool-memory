"""R5521. Intersect learned returns with a two-duration no-regression interval."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_confirmation_fallback as g
import torch

from research.runtime.rtm_protected_proposal import project_revision

r = g.r
REG = "d721293fb7882b8d058f4add0fc51ef441a66ba1"
LOCK = "b315c0b9793fdbdf2db7dad9f7df0b2b5ed61a01830693f2f84ee25ef3c6f852"
DEST = r.source.ROOT / "rtm-autoresearch-5521-confirmation-bounded-fallback.json"
NAMES = g.NAMES
POLICIES = ("both", "long", "short", "binary", "unrestricted")


def project(a, z, u, v):
    x = project_revision(a, z, u, v)
    if not ((x >= np.minimum(a, z)) & (x <= np.maximum(a, z))).all():
        raise ValueError("Outside return segment")
    for s in (u, v):
        if ((x - a) * (x + a - 2 * s) > 1e-14).any():
            raise ValueError("Unsafe projection")
    return np.stack(
        [
            x,
            project_revision(a, z, u, u),
            project_revision(a, z, v, v),
            np.where(x == z, z, a),
            z,
        ],
        -1,
    )


class Study(g.Study):
    def __init__(self, *args):
        super().__init__(*args)
        self.bounded = np.zeros((*self.out.shape, len(POLICIES)))
        self.moves = np.zeros((len(NAMES), 4))

    def measure(self, i, t, forecasts, p, y, u, v, w, sel):
        super().measure(i, t, forecasts, p, y, u, v, w, sel)
        a = forecasts[-2]
        for j, z in enumerate(forecasts):
            pred = project(a, z, u, v)
            x = pred[..., 0]
            gain = (pred - p[:, None]) * (2 * y[:, None] - p[:, None] - pred)
            self.bounded[i, t, :, :, j] += sel @ np.einsum("urn,rnl->unl", w, gain)
            mass = w.sum(0)
            move = z != a
            self.moves[j] += [
                mass[a != p].sum(),
                mass[move].sum(),
                mass[move & (x == a)].sum(),
                mass[(x != a) & (x != z)].sum(),
            ]

    def finish(self, labs, ref):
        self.check(False)
        np.testing.assert_allclose(self.out, self.bounded[..., -1], rtol=0, atol=1e-12)
        den = sum(l["windows"].reshape(6, 2, -1).sum(-1).T for l in labs)
        n, k = len(NAMES), len(POLICIES)
        blocks = self.bounded[..., :8, :, :].reshape(4, 2, 2, 2, 4, n, k).transpose(
            0, 3, 1, 2, 4, 5, 6
        ) / (32 * 64)
        guards = (
            self.bounded[..., 8:, :, :]
            .sum(0)
            .reshape(2, 2, 2, 6, n, k)
            .transpose(2, 0, 1, 3, 4, 5)
            / den[:, None, None, :, None, None]
        )
        env = blocks.mean((0, 2, 3, 4))
        means = env.mean(0)
        np.testing.assert_allclose(
            env, guards[:, :, :, 0].mean((1, 2)), atol=1e-12, rtol=0
        )
        harm = (guards[:, :, :, 1:] < -1e-12).sum((0, 1, 2, 3))
        errors = {}
        for name, x in (("blocks", blocks), ("guards", guards)):
            target = np.asarray(ref[name])
            errors[name] = float(np.abs(x[..., -1] - target).max())
            assert errors[name] < 1e-12
            np.testing.assert_allclose(
                x[..., -2, :],
                np.repeat(target[..., -2, None], k, axis=-1),
                atol=1e-12,
                rtol=0,
            )
        assert (
            not self.moves[-2, 1:].any()
            and (self.moves[:, 2:].sum(1) <= self.moves[:, 1] + 1e-9).all()
        )
        return {
            "means": means.tolist(),
            "harm": harm.tolist(),
            "byEnvironment": env.tolist(),
            "blocks": blocks.tolist(),
            "guards": guards.tolist(),
            "errors": errors,
            "moves": self.moves.tolist(),
            "pass": bool(
                means[0, 0]
                > max(means[1:, 0].max(), means[0, -1], 39.24562571581676e-6)
                and not harm[0, 0]
            ),
        }


@torch.no_grad()
def report(root):
    assert r.source.sha(g.DEST) == LOCK
    ref = json.loads(g.DEST.read_text())
    assert tuple(ref["names"]) == NAMES and tuple(ref["views"]) == r.VIEWS
    assert r.source.sha(r.DEST) == ref["source"] == g.LOCK
    assert r.source.sha(r.base.DEST) == ref["direct"] == g.DIRECT
    data = json.loads(r.DEST.read_text())
    prior = json.loads(r.base.DEST.read_text())
    assert data["files"] == [r.source.sha(r.hidden.path(j)) for j in range(8)]
    bd = np.asarray(prior["beta"][1])[:, -12:, 2]
    br = np.asarray(data["beta"])[:, 5, :54]
    beta = np.asarray(ref["beta"])
    np.testing.assert_array_equal(beta.mean(0), ref["betaTransfer"])
    args = (*r.hidden.weights(), torch.from_numpy(bd), torch.from_numpy(br), beta)
    results = {}
    for new, name in enumerate(("R5264", "R5473")):
        path = r.source.ROOT / r.pool.fixed.transfer.INPUT if new else r.source.DEST
        assert r.source.sha(path) == r.hidden.LOCKS[new][0]
        with np.load(path) as z:
            test = Study(new, z, *args)
            labs, _ = r.pool.replay(new, root, r.source.ROOT, test)
            results[name] = test.finish(labs, ref[name])
    return {
        "run": 5521,
        "registration": REG,
        "source": LOCK,
        "names": NAMES,
        "policies": POLICIES,
        "axes": {
            "blocks": "panel environment schedule error family name policy",
            "guards": "environment schedule error window name policy",
            "moves": "name [active proposed blocked reduced]",
        },
        "windows": ref["windows"],
        "pass": all(e["pass"] for e in results.values()),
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
    print(result["pass"])
