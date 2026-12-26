"""R5318. Does scaling the relation inside attention improve tool prediction?"""

import json
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_attention_strength as attention
import rtm_carry_online_budget_observation_order as joint
import torch

LOCK = "794d02c6e8d28d490478a2efe8419c2dd9797b25f7a396340c8b588c23b587b9"
REG = attention.REG
bound, prior, base, risk, f = joint.bound, joint.prior, joint.base, joint.risk, joint.f
MODES = (
    "inside",
    "outside",
    "internal",
    "off",
    "scaledDirect",
    "scaledLinear",
    "direct",
    "linearized",
)
METHODS = (*MODES, "first", "odds", "F")


def channels(inside, q, d, linear, strength):
    if not (
        inside.shape == q.shape == d.shape == linear.shape
        and strength.shape == (3, q.shape[2])
    ):
        raise ValueError("Mismatched ordering or write bank")
    if not ((strength >= 0) & (strength <= 1)).all():
        raise ValueError("Invalid confidence")
    np.testing.assert_array_equal(
        strength, np.broadcast_to(strength[0], strength.shape)
    )
    s = strength[:, None, :, None]
    return np.stack(
        (inside, q * s, q, np.zeros_like(q), d * s, linear * s, d, linear), axis=2
    )


def proposals(doc, t, prob, values, coeff, signals):
    # Remap signal index names, not the gates. Both direct controls retain
    # their original head. The other six channels share the internal head.
    params = {}
    for u in range(3):
        for name in MODES:
            _, cuts, logits = coeff[
                risk.repair.MODELS[1],
                "direct" if name in ("direct", "scaledDirect") else "internal",
            ]
            params[u, name] = name, cuts, logits
    steps = []
    with (
        patch.object(f.fit.data, "METHODS", MODES),
        patch.multiple(f, LEARNED=MODES, METHODS=METHODS),
    ):
        for step in f.changes({**doc, "signals": signals}, t, prob, values, params):
            np.testing.assert_array_equal(
                step[:, 3], np.broadcast_to(step[0, 3], step[:, 3].shape)
            )
            steps.append(step[:, : len(MODES)] + doc["one"][t])
    assert len(steps) == 5
    return steps


def forecast(anchor, raw, obs, gate):
    ctx = prior.context(torch.from_numpy(obs[3]))
    variants = prior.corrected(anchor[:, None], raw)
    np.testing.assert_allclose(variants[:, 3], anchor, rtol=0, atol=1e-14)
    fixed = np.stack([obs[3][:, 8], obs[3][:, 8] + obs[4], obs[5]])
    preds = np.stack(
        [gate(ctx, torch.from_numpy(v)).numpy() for v in variants.transpose(1, 0, 2)],
        axis=1,
    )
    return np.concatenate([preds, np.broadcast_to(fixed, (3, *fixed.shape))], axis=1)


def measure(pred, obs, y, one):
    h, b, q = obs[0]
    gain = (one[obs[0]] - y[h, q]) ** 2 - (pred - y[h, q]) ** 2
    totals = [
        np.bincount(h * 9 + b, v, minlength=256 * 9) for v in gain.reshape(-1, len(q))
    ]
    return np.array(totals).reshape(3, len(METHODS), 256, 9) / 64, gain[:, [0, 1, 2]]


def collect(doc0, archive, gate, *, alternate=None):
    models = bound.routed.anchor.restore(doc0)
    tables, cuts = prior.pair.calibrate(prior.pair.prior.calibration())
    test, _, _ = prior.pair.prior.base.prepare()
    src = risk.load(False)
    assert doc0["test"] == src[-1]
    linear = bound.routed.linear.inputs() if alternate is None else None
    with np.load(risk.transfer.QWEN) as ar:
        writes = [ar[f"writes{i}"] for i in range(4)]
    blocks = {}
    windows = {}
    counts = {}
    gap = 0.0
    changed = 0
    for i, t, name, doc, (y, masks), reads, obs in risk.panels(False, src):
        if t == 0:
            prob, _ = f.inputs(i, doc)
            values = f.duration.verify(i)
            coeff = f.coefficients(i)
            strength = archive[f"strength{i}"]
            probe = torch.from_numpy(writes[i]).flatten(0, 1)
            np.testing.assert_array_equal(
                strength, attention.confidence(probe).reshape(strength.shape).numpy()
            )
            signals = channels(
                archive[f"inside{i}"],
                reads[:, 1, :, 0] if alternate is None else alternate[i][:, :, 0],
                reads[:, 1, :, 1],
                linear[i, 1] if alternate is None else alternate[i][:, :, 2],
                strength,
            )
        orders = prior.prev.aligned(obs, writes[i])
        np.testing.assert_array_equal(strength[:, obs[1]], strength[:, obs[2]])
        one = doc["one"][t]
        h, b, q = obs[0]
        for seed, raw in enumerate(proposals(doc, t, prob[t], values, coeff, signals)):
            a = prior.anchor(orders, obs, models[1, seed, 1], reads[:, 1, seed, 1], one)
            pred = forecast(a, raw[:, :, h, b, q], obs, gate)
            changed += int((abs(pred[:, 0] - pred[:, 1]) > 1e-12).sum())
            score, detail = measure(pred, obs, y, one)
            for e, env in enumerate(risk.ENVS):
                key = env + "/" + name + "/initial"
                sl = slice(e * 128, e * 128 + 128)
                part = slice(128 * i, 128 * i + 128)
                p, m = base.decisions(test[key][1], tables, cuts, seed, part)
                w = test[key][0][part]
                r = blocks.setdefault(key, np.zeros((16, 2, 11)))
                z = windows.setdefault(key, np.zeros((6, 2, 3)))
                n = counts.setdefault(key, np.zeros(6))
                valid = h // 128 == e
                ids = h[valid] - 128 * e, b[valid]
                mask = np.stack(
                    [masks[k][h[valid], q[valid]] for k in bound.WINDOWS]
                ).astype(float)
                if seed == 0:
                    n += np.stack(
                        [masks[k][sl].sum(1) @ w.sum(1) for k in bound.WINDOWS]
                    )
                for u, rate in enumerate(base.RATES):
                    avg, _ = prior.partial.corrected(score[:, :, sl], p[1], m[1], rate)
                    r[4 * i : 4 * i + 4, u] += (avg * w).reshape(11, 4, 32, 9).sum(
                        (2, 3)
                    ).T / 80
                    mass = prior.mass(p[1], m[1], rate)[ids].T * w[ids]
                    z[:, u] += (
                        mask @ np.einsum("rn,rmn->nm", mass, detail[:, :, valid]) / 5
                    )
    for k in blocks:
        assert counts[k].min() > 0
        windows[k] /= counts[k][:, None, None]
        gap = max(gap, float(abs(windows[k][0] - blocks[k].mean(0)[:, :3]).max()))
    assert len(blocks) == 4
    return blocks, windows, gap, changed


def summarize(blocks):
    x = np.stack(
        [[blocks[e + "/" + s + "/initial"] for s in f.SCHEDULES] for e in risk.ENVS]
    )
    assert x.shape == (2, 2, 16, 2, 11)
    x = x.transpose(0, 2, 1, 3, 4).reshape(2, 4, 4, 2, 2, 11)
    avg, se, ok, c = prior.simultaneous(x[..., :1] - x[..., 1:])
    assert avg.size == 80
    wins = (ok & (avg > c * se)).sum((0, 1, 2))
    return {
        "estimate": avg.tolist(),
        "radius": (c * se).tolist(),
        "valid": ok.tolist(),
        "critical": c,
        "wins": wins.tolist(),
        "pass": bool(wins.sum() == 80),
    }


@torch.no_grad()
def report(path=f.ROOT / "rtm-autoresearch-5317-attention-strength.npz"):
    assert f.pred.sha(path) == LOCK
    anchor = bound.routed.anchor
    assert f.pred.sha(anchor.BASE) == anchor.LOCK
    data = json.loads(anchor.BASE.read_text())
    ref = joint.prior_data()
    target = f.ROOT / "rtm-autoresearch-5309-order-bound.json"
    assert (
        f.pred.sha(target)
        == "98d4351b090934928d658e9dd1cc9296898f749e5439509205ec6f55266b51ee"
    )
    ceiling = json.loads(target.read_text())
    gate = prior.OrderTrust(np.array(ref["moments"][0]))
    with np.load(path) as archive:
        assert str(archive["source"]) == attention.source()
        assert str(archive["registration"]) == REG
        np.testing.assert_array_equal(archive["ordinary"], [6, 0])
        np.testing.assert_array_equal(archive["weights"], f.pred.locks()[1])
        for i in range(4):
            assert archive[f"audit{i}"].max() < 1e-8
        blocks, windows, error, changed = collect(data, archive, gate)
    for key, row in blocks.items():
        baseline = np.array(ref["blocks"][key])[:, :, 0]
        error = max(
            error,
            float(abs(row[..., [2, 8, 9, 10]] - baseline[..., [0, 8, 9, 10]]).max()),
            float(
                abs(
                    windows[key][..., 2]
                    - np.array(ceiling["results"][key]["gain"])[:, :, 0, 0]
                ).max()
            ),
        )
    assert error < 1e-12, error
    summary = summarize(blocks)
    losses = np.sum([(v[1:] < -1e-12).sum((0, 1)) for v in windows.values()], axis=0)
    summary["pass"] = summary["pass"] and not bool(losses[0])
    return {
        "run": 5318,
        "registration": REG,
        "sources": [LOCK, joint.bound.LOCK, f.pred.sha(target)],
        "arm": ref["arms"][0],
        "exploratory": True,
        "env": risk.ENVS,
        "schedules": f.SCHEDULES,
        "rates": base.RATES,
        "methods": METHODS,
        "windows": bound.WINDOWS,
        "windowMethods": METHODS[:3],
        "draws": prior.partial.DRAWS,
        "seeds": prior.partial.SEEDS,
        "changed": changed,
        "error": error,
        "blocks": {k: x.tolist() for k, x in blocks.items()},
        "gains": {k: v.tolist() for k, v in windows.items()},
        "losses": losses.tolist(),
        **summary,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
