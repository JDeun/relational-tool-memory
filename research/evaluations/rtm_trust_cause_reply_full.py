"""R1707. Apply exactly the frozen discounts to all four states and both outcomes."""

import numpy as np
import rtm_trust_cause_reply_paired_score as paired
import torch

trial, seal = paired.trial, paired.seal
PATH = seal.root / "rtm-autoresearch-1707-full.npz"
LOCK = "f5494f213c6915dcb7b69d9cfff742949f2f9931ba8cac243f65b8957ff7c1a9"
ARMS = trial.ARMS + ("half",)


def prepare():
    forecasts, _, ww = paired.read(LOCK)
    with np.load(trial.pairs.PATH, allow_pickle=False) as f:
        a, b, omit = f["joint"].reshape(3, -1, 4, 2)
    tools = []
    for original, weights, earlier in zip((a, b), ww, forecasts, strict=True):
        out = []
        for w in [*weights.reshape(8, -1), np.full(len(a), 0.5)]:
            full = original + w[:, None, None] * (omit - original)
            assert full.min() >= -1e-12
            np.testing.assert_allclose(full.sum((-2, -1)), 1, rtol=0, atol=1e-10)
            p = full[..., 1].sum(-1)
            x = earlier["no_relation"].ravel()
            np.testing.assert_allclose(
                p, x + w * (earlier["omit"].ravel() - x), atol=1e-10, rtol=0
            )
            out.append(p)
        tools.append(np.stack(out))
    p = np.stack(tools).reshape(2, len(ARMS), 8, 32, 64)
    return {
        "source": np.array(LOCK),
        "names": np.array(ARMS),
        "tool": p,
        "mean": p.mean(0),
        "variance": (p[0] - p[1]) ** 2 / 4,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    trial.pairs.base.save(prepare(), PATH)
