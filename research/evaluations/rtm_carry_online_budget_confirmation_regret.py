"""R5505. Compare request-wise minimax regret with fixed and posterior revisions."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_confirmation_frontier as frontier
import rtm_carry_online_budget_confirmation_pooling as pool
import torch

from research.runtime.rtm_minimax_revision import minimax_revision

REG = "3656cb5a83c3cbbedbcbf7dea84919212b4cb112"
LOCK = "78f2725c48a4669a961187be999eea5d0feeedbe2cb89c10d44304e66950172d"
ROOT = pool.source.ROOT
DEST = ROOT / "rtm-autoresearch-5505-confirmation-regret.json"
NAMES = pool.base.NAMES
POLICIES = (
    "regret",
    "zero",
    "tenth",
    "half",
    "one",
    "long",
    "short",
    "equal",
    "posterior",
)
RATES = np.array([0, 0.1, 0.5, 1.0])


def forecasts(q, r, u, v, log):
    if not np.isfinite(log).all():
        raise ValueError("Invalid current likelihood")
    lo, hi = np.minimum(q, r), np.maximum(q, r)
    weight = np.exp(-np.logaddexp(0, -log))
    est = [u, v, (u + v) / 2, u + weight * (v - u)]
    return np.stack(
        [
            minimax_revision(q, r, u, v),
            *(q + t * (r - q) for t in RATES),
            *(np.clip(x, lo, hi) for x in est),
        ],
        axis=-1,
    )


class Collector:
    def __init__(self):
        self.out = np.zeros((4, 2, 2, 20, len(NAMES), len(POLICIES)))
        self.freq = np.zeros((len(NAMES), 6))
        self.seen = np.zeros((4, 2), int)

    def __call__(self, i, t, d, lab, streams, heads, values):
        self.seen[i, t] += 1
        h, b, k = d["index"]
        p = d["first"]
        u, v = values[:, 1, t][:, h, b, k]
        y = lab["y"][h, k].astype(float)
        sel = pool.base.src.side.groups(d, lab)
        cur = pool.base.prev.previous(d)
        for _, j, x, q, w in streams:
            r = heads[j](torch.from_numpy(q), x).numpy()[..., 2]
            pred = forecasts(q, r, u, v, d["log"])
            gain = (pred - p[:, None]) * (2 * y[:, None] - p[:, None] - pred)
            self.out[i, t, :, :, j] += sel @ np.einsum("urn,rnl->unl", w, gain)
            active = q != r
            z = pred[..., 0]
            total = w.sum(0)
            keep = (z == q) & active
            full = (z == r) & active
            use = active & ~keep
            before = keep[:, cur - 1] & active[:, cur]
            self.freq[j] += [
                total[active].sum(),
                total[keep].sum(),
                total[full].sum(),
                total[use & ~full].sum(),
                total[:, cur][before].sum(),
                total[:, cur][before & use[:, cur]].sum(),
            ]

    def finish(self, labs, ref, audit):
        assert (self.seen == 1).all()
        np.testing.assert_allclose(
            self.freq[:, 0], self.freq[:, 1:4].sum(1), atol=1e-8, rtol=0
        )
        out = self.out
        n, k = len(NAMES), len(POLICIES)
        den = sum(l["windows"].reshape(6, 2, -1).sum(-1).T for l in labs)
        blocks = out[..., :8, :, :].reshape(4, 2, 2, 2, 4, n, k).transpose(
            0, 3, 1, 2, 4, 5, 6
        ) / (32 * 64)
        guards = (
            out[..., 8:, :, :]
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
        errors = []
        for j, name in enumerate(NAMES):
            row = audit["curves"][name]
            reference = frontier.gain(
                np.asarray(row["guardCoefficients"])[:, None], RATES
            )
            avg = frontier.gain(np.asarray(row["meanCoefficients"]), RATES)
            part = guards[:, :, :, 1:, j, 1:5].reshape(40, 4)
            errors.append(
                [
                    float(abs(reference - part).max()),
                    float(abs(avg - means[j, 1:5]).max()),
                ]
            )
        assert np.max(errors) < 1e-12
        return {
            "means": means.tolist(),
            "byEnvironment": env.tolist(),
            "harm": harm.tolist(),
            "target": ref["target"],
            "blocks": blocks.tolist(),
            "guards": guards.tolist(),
            "counts": self.freq.tolist(),
            "errors": errors,
            "pass": bool(
                means[0, 0] > max(means.ravel()[1:].max(), ref["target"])
                and not harm[0, 0]
            ),
        }


def report(root):
    path = ROOT / "rtm-autoresearch-5504-confirmation-frontier.json"
    assert pool.source.sha(path) == LOCK
    fixed = json.loads(path.read_text())
    results = {}
    for new, name in enumerate(("R5264", "R5473")):
        collector = Collector()
        refpath = pool.secondary.DEST if new else pool.prev.DEST
        assert pool.source.sha(refpath) == fixed[name]["source"]
        labs, ref = pool.replay(new, root, ROOT, collector)
        results[name] = collector.finish(labs, ref, fixed[name])
    return {
        "run": 5505,
        "registration": REG,
        "reference": LOCK,
        "names": NAMES,
        "policies": POLICIES,
        "axes": {
            "blocks": "panel environment schedule error family name policy",
            "guards": "environment schedule error window name policy",
            "means": "name policy",
            "counts": "name (different, keep, full, partial, previousKeepAndEligible, reuse)",
        },
        "windows": pool.trial.score.WINDOWS,
        "pass": all(a["pass"] for a in results.values()),
        **results,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    torch.set_num_threads(1)
    result = report(parser.parse_args().root)
    pool.prev.cache.write(DEST, result)
    print(result["pass"])
