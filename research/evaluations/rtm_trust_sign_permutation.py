"""R1652. Match shuffled sign trajectories by family, block and observed agreement."""

import numpy as np
import rtm_trust_sign_rule as rule
import torch

trial = rule.trial
LOCK = "e90c2cfa851c9c6b593a453227389ccb25254e081f11479ddbb4669d74a158d2"
b = trial.b


def permutations(first, n=20000):
    same = np.asarray(first)[:, None] >= np.asarray(trial.blocks.CUTS)
    key = np.column_stack([np.arange(64) // 8, same])
    _, idx, size = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    idx = idx.ravel()
    rng = np.random.default_rng(165201)
    draws = np.empty((n, 64), int)
    exact = np.zeros((64, 64))
    for j in range(len(size)):
        group = np.flatnonzero(idx == j)
        draws[:, group] = rng.permuted(np.broadcast_to(group, (n, len(group))), axis=1)
        exact[np.ix_(group, group)] = 1 / len(group)
    np.testing.assert_array_equal(idx[draws], np.broadcast_to(idx, draws.shape))
    assert (np.sort(draws, axis=1) == np.arange(64)).all()
    return draws, exact, size


def stats(gain, draws, exact):
    # gain[receiver,donor] averages both rows of a pair over the complete horizon.
    matches = gain.diagonal()
    center = (gain * exact).sum(1)
    observed = float(matches.mean())
    shifted = gain[np.arange(64), draws].mean(1) - center.mean()
    actual = observed - float(center.mean())
    diff = matches - center
    leave = (diff.sum() - diff) / 63
    # Drop the same pair as receiver and donor, then renormalize its stratum.
    drop = []
    for i in range(64):
        keep = np.arange(64) != i
        w = exact[keep][:, keep]
        w = w / w.sum(1, keepdims=True)
        drop.append(float((matches[keep] - (gain[keep][:, keep] * w).sum(1)).mean()))
    row = {
        "leavePairRange": [min(drop), max(drop)],
        "gain": observed,
        "expected": float(center.mean()),
        "advantage": actual,
        "randomRange": np.quantile(shifted, [0.025, 0.975]).tolist(),
        "leaveReceiverRange": [float(leave.min()), float(leave.max())],
        "tail": float((1 + (shifted >= actual - 1e-12).sum()) / (len(shifted) + 1)),
    }
    return row, shifted


def report():
    assert b.decoder.sha256_file(rule.PATH) == LOCK
    with np.load(rule.PATH, allow_pickle=False) as f:
        values = dict(zip(f["names"].tolist(), f["predictions"], strict=True))
    _, old, signals, _ = trial.data()
    draws, exact, counts = permutations(old["firstDifference"]["active"])
    _, y, _ = trial.score.plan.age.controls()["pairs"]
    y = y.reshape(128, 64)
    controls = np.stack([values[k] for k in ("down", "off", "up")])
    risk = (controls[..., 1].sum(-1) - y) ** 2
    block = (risk[1] - risk)[:, :, 16:].reshape(3, 64, 2, 3, 16).sum(-1) / 64
    out = {}
    samples = []
    for m, signal in signals.items():
        slots = [
            trial.blocks.surf.baseline.trial.data.ORDER.index(("active", cut))
            for cut in trial.blocks.CUTS
        ]
        signs = 1 + np.sign(np.array(signal)[:, slots]).astype(int)
        observed = values[m + "_sign"]
        np.testing.assert_array_equal(observed[:, :16], controls[1, :, :16])
        for j, t in enumerate(trial.blocks.CUTS):
            np.testing.assert_allclose(
                observed[:, t : t + 16],
                controls[signs[:, j], np.arange(128), t : t + 16],
                rtol=0,
                atol=1e-10,
            )
        gain = np.zeros((64, 64))
        for side in range(2):
            for j in range(3):
                gain += (
                    block[signs[side::2, j][None, :], np.arange(64)[:, None], side, j]
                    / 2
                )
        actual = risk[1] - (observed[..., 1].sum(-1) - y) ** 2
        np.testing.assert_allclose(
            gain.diagonal(), actual.reshape(64, -1).mean(1), rtol=0, atol=1e-12
        )
        out[m], sample = stats(gain, draws, exact)
        samples.append(sample)
    best = np.max(samples, axis=0)
    for v in out.values():
        v["maxTail"] = float(
            (1 + (best >= v["advantage"] - 1e-12).sum()) / (len(best) + 1)
        )
    return {
        "run": 1652,
        "source": LOCK,
        "newTargets": 0,
        "sizes": counts.tolist(),
        "mobilePairs": int(counts[counts > 1].sum()),
        "draws": len(draws),
        "rows": out,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())
