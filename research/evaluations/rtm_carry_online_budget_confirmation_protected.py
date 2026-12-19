"""R5506. Protect the direct reference under both duration hypotheses."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_confirmation_regret as old
import torch

from research.runtime.rtm_protected_proposal import project_revision

REG = "2d527993adc869fec2ce78189fcc851dd25dbec9"
LOCK = "ff5cdbe03b20a3d6a547adbb7207cfb9a5470a735cee2b93b7cc5c5600c1c687"
DEST = old.ROOT / "rtm-autoresearch-5506-confirmation-protected.json"
POLICIES = ("both", "reference", "unrestricted", "long", "short", "binary")
N, K = len(old.NAMES), len(POLICIES)


def choices(c, x, u, v):
    p = project_revision(c, x, u, v)
    for s in (u, v):
        if ((p - c) * (p + c - 2 * s) > 1e-14).any():
            raise ValueError("Expected-loss safeguard failed")
    return np.stack(
        [
            p,
            c,
            x,
            project_revision(c, x, u, u),
            project_revision(c, x, v, v),
            np.where(p == x, x, c),
        ],
        axis=-1,
    )


def proposals(heads, streams):
    # Form all proposals at one seed before using that seed's direct reference.
    group = []
    for idx, (seed, j, x, q, w) in enumerate(streams):
        if (seed, j) != divmod(idx, N):
            raise ValueError("Misaligned readouts")
        r = heads[j](torch.from_numpy(q), x).numpy()[..., 2]
        if j == 0:
            base, weight = q, w
        else:
            np.testing.assert_array_equal(base, q)
            np.testing.assert_array_equal(weight, w)
        group.append(r)
        if j == N - 1:
            yield q, w, q + 0.1 * (group[1] - q), group
            group = []
    if group:
        raise ValueError("Incomplete seed")


class Study:
    def __init__(self):
        self.out = np.zeros((4, 2, 2, 20, N, K))
        self.counts = np.zeros((N, 4))
        self.seen = np.zeros((4, 2), int)

    def __call__(self, i, t, d, lab, streams, heads, values):
        h, b, k = d["index"]
        p = d["first"]
        u, v = values[:, 1, t][:, h, b, k]
        y = lab["y"][h, k].astype(float)
        sel = old.pool.base.src.side.groups(d, lab)
        for q, w, c, group in proposals(heads, streams):
            self.seen[i, t] += 1
            total = w.sum(0)
            for j, r in enumerate(group):
                x = old.minimax_revision(q, r, u, v)
                pred = choices(c, x, u, v)
                gain = (pred - p[:, None]) * (2 * y[:, None] - p[:, None] - pred)
                self.out[i, t, :, :, j] += sel @ np.einsum("urn,rnl->unl", w, gain)
                changed = x != c
                z = pred[..., 0]
                self.counts[j] += [
                    total[changed].sum(),
                    total[changed & (z == x)].sum(),
                    total[(z != x) & (z != c)].sum(),
                    total[changed & (z == c)].sum(),
                ]

    def finish(self, labs, ref):
        assert (self.seen == 5).all()
        np.testing.assert_allclose(
            self.counts[:, 0], self.counts[:, 1:].sum(1), atol=1e-8, rtol=0
        )
        den = sum(l["windows"].reshape(6, 2, -1).sum(-1).T for l in labs)
        blocks = self.out[..., :8, :, :].reshape(4, 2, 2, 2, 4, N, K).transpose(
            0, 3, 1, 2, 4, 5, 6
        ) / (32 * 64)
        guards = (
            self.out[..., 8:, :, :]
            .sum(0)
            .reshape(2, 2, 2, 6, N, K)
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
        for k, a in (("blocks", blocks), ("guards", guards)):
            z = np.asarray(ref[k])
            errors[k] = [
                float(abs(a[..., 1] - z[..., 1:2, 2]).max()),
                float(abs(a[..., 2] - z[..., 0]).max()),
            ]
            assert max(errors[k]) < 1e-12
        return {
            "means": means.tolist(),
            "minusReference": (means - means[:, 1:2]).tolist(),
            "byEnvironment": env.tolist(),
            "harm": harm.tolist(),
            "target": ref["target"],
            "blocks": blocks.tolist(),
            "guards": guards.tolist(),
            "counts": self.counts.tolist(),
            "errors": errors,
            "pass": bool(
                means[0, 0] > max(means.ravel()[1:].max(), ref["target"])
                and not harm[0, 0]
            ),
        }


def report(root):
    assert old.pool.source.sha(old.DEST) == LOCK
    audit = json.loads(old.DEST.read_text())
    assert audit["names"][1] == "direct" and audit["policies"][:3] == [
        "regret",
        "zero",
        "tenth",
    ]
    results = {}
    for new, key in enumerate(("R5264", "R5473")):
        study = Study()
        labs, _ = old.pool.replay(new, root, old.ROOT, study)
        results[key] = study.finish(labs, audit[key])
    return {
        "run": 5506,
        "registration": REG,
        "reference": LOCK,
        "names": old.NAMES,
        "policies": POLICIES,
        "axes": audit["axes"] | {"counts": "name (different, full, partial, hold)"},
        "windows": audit["windows"],
        "pass": all(row["pass"] for row in results.values()),
        **results,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    torch.set_num_threads(1)
    result = report(parser.parse_args().root)
    old.pool.prev.cache.write(DEST, result)
    print(result["pass"])
