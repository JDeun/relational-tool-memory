"""R5321. Paired strength comparisons under one simultaneous confidence band."""

import json

import numpy as np
import rtm_carry_online_budget_strength_score as local
import rtm_carry_online_budget_strength_transfer as transfer
import torch

REG = "1242c3fbc9edd6c345262f07192d2e024cfbb8c1"
INPUT = "b698bd0b1c7bbdca209ca7d891c0dab7206eeb1b4c9f49bd87eb64ef88f30f43"
QWEN = "9fc0402335e71a47776e5de377416f9345e972cbda23507438c49740afa37fbc"
CEILING = "98d4351b090934928d658e9dd1cc9296898f749e5439509205ec6f55266b51ee"
f, risk, prior, bound = local.f, local.risk, local.prior, local.bound


def arrays(blocks):
    x = np.stack(
        [[blocks[e + "/" + s + "/initial"] for s in f.SCHEDULES] for e in risk.ENVS]
    )
    assert x.shape == (2, 2, 16, 2, 11) and np.isfinite(x).all()
    return x.transpose(0, 2, 1, 3, 4).reshape(2, 4, 4, 2, 2, 11)


def paired(q, g):
    # Reuse the same history draws in both arms.
    x = np.stack((arrays(q), arrays(g)), axis=-2)
    return prior.simultaneous(x[..., :1] - x[..., 1:])


def panels(scores):
    data, index = transfer.prior.build()
    with np.load(transfer.prior.INPUT) as source:
        for k, v in data.items():
            np.testing.assert_array_equal(source[k], v)
    original = bound.routed.prior.gemma()[1]
    archive = {}
    gaps = []
    path = f.ROOT / "rtm-autoresearch-5317-attention-strength.npz"
    assert f.pred.sha(path) == local.LOCK
    strength = local.attention.confidence(torch.from_numpy(data["x"])).numpy()
    with np.load(path) as q:
        for i, ix in enumerate(index):
            s = q[f"strength{i}"]
            np.testing.assert_array_equal(strength[ix], s)
            new = np.stack([scores[:, 0, j] for j in ix])
            assert new.shape == original[i][:, :, 0].shape == q[f"inside{i}"].shape
            archive[f"strength{i}"] = s
            archive[f"inside{i}"] = new
            gap = abs(new - original[i][:, :, 0] * s[:, None, :, None]).max(-1)
            gaps.append(
                [float(gap.max()), float(gap.mean()), int((gap > 1e-8).sum()), gap.size]
            )
    return original, archive, gaps


@torch.no_grad()
def report(path=transfer.RESULT):
    assert f.pred.sha(transfer.INPUT) == INPUT
    scores, meta = transfer.verify(path)
    original, archive, gaps = panels(scores)
    anchor = bound.routed.anchor
    qpath = f.ROOT / "rtm-autoresearch-5318-strength-score.json"
    cpath = f.ROOT / "rtm-autoresearch-5309-order-bound.json"
    assert f.pred.sha(qpath) == QWEN and f.pred.sha(cpath) == CEILING
    assert f.pred.sha(anchor.BASE) == anchor.LOCK
    q = json.loads(qpath.read_text())
    assert tuple(q["methods"]) == local.METHODS
    ref = local.joint.prior_data()
    ceiling = json.loads(cpath.read_text())
    gate = prior.OrderTrust(np.array(ref["moments"][0]))
    blocks, windows, err, changed = local.collect(
        json.loads(anchor.BASE.read_text()), archive, gate, alternate=original
    )
    for k, row in blocks.items():
        baseline = np.array(ref["blocks"][k])[:, :, 1]
        err = max(
            err,
            float(abs(row[..., [2, 8, 9, 10]] - baseline[..., [0, 8, 9, 10]]).max()),
            float(
                abs(
                    windows[k][..., 2]
                    - np.array(ceiling["results"][k]["gain"])[:, :, 1, 0]
                ).max()
            ),
            float(
                abs(
                    row[..., [3, 4, 6, 8, 9, 10]]
                    - np.array(q["blocks"][k])[..., [3, 4, 6, 8, 9, 10]]
                ).max()
            ),
        )
    avg, se, valid, c = paired(q["blocks"], blocks)
    assert avg.size == 160
    err = max(err, float(abs(avg[..., 0, :] - q["estimate"]).max()))
    assert err < 1e-12, err
    wins = (valid & (avg > c * se)).sum((0, 1, 2))
    losses = np.stack(
        (
            q["losses"],
            np.sum([(v[1:] < -1e-12).sum((0, 1)) for v in windows.values()], axis=0),
        )
    )
    return {
        "run": 5321,
        "registration": REG,
        "exploratory": True,
        "sources": [QWEN, INPUT, transfer.OLD, local.LOCK, CEILING, bound.LOCK],
        "arms": ref["arms"],
        "methods": local.METHODS,
        "env": risk.ENVS,
        "schedules": f.SCHEDULES,
        "rates": local.base.RATES,
        "windows": bound.WINDOWS,
        "windowMethods": local.METHODS[:3],
        "seeds": prior.partial.SEEDS,
        "draws": prior.partial.DRAWS,
        "gemma": meta,
        "gemmaBlocks": {k: v.tolist() for k, v in blocks.items()},
        "gemmaGains": {k: v.tolist() for k, v in windows.items()},
        "gemmaGaps": gaps,
        "changed": [q["changed"], changed],
        "error": err,
        "estimate": avg.tolist(),
        "radius": (c * se).tolist(),
        "valid": valid.tolist(),
        "critical": c,
        "wins": wins.tolist(),
        "losses": losses.tolist(),
        "pass": bool(wins.sum() == 160 and not losses[:, 0].any()),
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
