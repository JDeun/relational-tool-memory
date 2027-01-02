"""R5292. Ask whether the same three reads add to a strong trained direct prediction."""

import json
import sys

import numpy as np
import rtm_carry_online_budget_backbone_anchor as prior
import rtm_carry_online_budget_paired_bilinear as linear
import torch

REG = "4fa7fe707ffb94e830439474b99acaf2e97a7b9b"
SOURCE = prior.f.ROOT / "rtm-autoresearch-5290-backbone-anchor.json"
LOCK = "7a821c8590339bd592d1b22b11d9aeaad2bf1ba2d619423455218cf68a974d9e"
SEEDS = (529201, 529202)
risk, f, anchor = prior.risk, prior.f, prior.anchor
ARMS = ("Qwen4476", "Gemma4476")
NAMES = (
    "internal",
    "riskDirect",
    "direct",
    "sham",
    "otherDirect",
    "first",
    "odds",
    "F",
    "bilinear",
)


def combine(stack, raw, other):
    # R5280 direct, unconstrained by the internal training table.
    point = stack.copy()
    point[3] = stack[1]
    pred = prior.combine(point, raw)
    pred[:, 4] = risk.residual.apply(point[3], other)[0]
    np.testing.assert_array_equal(pred[0, 1], stack[1])
    return pred


def estimate(data, draws=20000):
    assert data.shape == (4, 2, 128, 2, 2, 8)
    means = []
    samples = []
    for e, seed in enumerate(SEEDS):
        x = data[:, e].reshape(512, -1)
        w = np.random.default_rng(seed).multinomial(32, [1 / 32] * 32, (draws, 16))
        means.append(x.mean(0).reshape(2, 2, 8))
        samples.append((w.reshape(draws, 512) @ x / 512).reshape(draws, 2, 2, 8))
    p = np.concatenate(means)
    b = np.concatenate(samples, axis=1)
    p = np.concatenate([p, p.mean(0, keepdims=True)])
    b = np.concatenate([b, b.mean(1, keepdims=True)], axis=1)
    assert p.size == 80
    se = b.std(0, ddof=1)
    ok = (se > 0) & (np.ptp(b, axis=0) > 0)
    z = np.divide(abs(b - p), se, where=ok, out=np.zeros_like(b))
    c = float(np.quantile(z.max((1, 2, 3)), 0.95, method="higher"))
    return p, se, ok, c


def summarize(avg, jack):
    p, se, valid, c = estimate(jack)
    keys = [f"{e}/{s}/all" for e in risk.ENVS for s in f.SCHEDULES]
    results, decisions = {}, {}
    assert len(avg) == 24
    for j, arm in enumerate(ARMS):
        for i, k in enumerate([*keys, "pooled"]):
            if i < 4:
                np.testing.assert_allclose(
                    p[i, j], avg[k][j, 0] - avg[k][j, 1:], atol=1e-14, rtol=0
                )
            results.setdefault(k, {})[arm] = {
                name: {
                    "estimate": float(x),
                    "lo": float(x - c * y) if ok else None,
                    "hi": float(x + c * y) if ok else None,
                }
                for name, x, y, ok in zip(
                    NAMES[1:], p[i, j], se[i, j], valid[i, j], strict=True
                )
            }
        wins = int((valid[:4, j] & (p[:4, j] > c * se[:4, j])).sum())
        losses = [k for k in avg if k not in keys and avg[k][j, 0] < -1e-14]
        decisions[arm] = {
            "pass": wins == 32 and not losses,
            "losses": losses,
            "bounds": wins,
        }
    return {
        "results": results,
        "decisions": decisions,
        "valid": int(valid.sum()),
        "critical": c,
    }


def report(observer=None, transform=None):
    assert f.pred.sha(SOURCE) == LOCK and f.pred.sha(anchor.BASE) == anchor.LOCK
    base = json.loads(SOURCE.read_text())
    assert tuple(base["sources"]) == prior.LOCKS
    files = (prior.QBASE, prior.QLIN, risk.transfer.RESULT, prior.routed.RESULT)
    assert tuple(f.pred.sha(file) for file in files) == prior.LOCKS
    gemma = prior.gemma()
    tables = linear.inputs()
    ref = json.loads(anchor.BASE.read_text())
    models = anchor.restore(ref)
    source = risk.load(False)
    assert ref["test"] == source[-1] and ref["reads"][1] == f.pred.sha(
        risk.transfer.QWEN
    )
    rows = [{} for _ in range(4)]
    replay = [{} for _ in range(4)]
    jack = np.empty((4, 2, 128, 2, 2, 8))
    hashes = []
    for i, t, name, doc, (y, masks), reads, obs in risk.panels(False, source):
        if t == 0:
            prob, _ = f.inputs(i, doc)
            values = f.duration.verify(i)
            weights = f.coefficients(i)
        one = doc["one"][t]
        w = doc["prob"][t]
        gain = np.zeros((2, 9, *one.shape))
        past = np.zeros_like(gain)
        stacks = []
        for j, k, stack in risk.predictions(models, one, reads, obs):
            assert (
                f.raw.digest(stack) == ref["predictions"][10 * (2 * i + t) + 5 * j + k]
            )
            if j == 1:
                stacks.append(stack)
        other = [
            v[:, 1].copy()
            for v in prior.proposals(
                doc, t, prob[t], values, weights, reads, gemma[0][i], 0
            )
        ]
        assert len(other) == len(stacks) == 5
        q = reads[:, 1, :, 0]
        signals = np.stack([q, np.zeros_like(q), tables[i, 1]], axis=2)
        for j, g in enumerate((signals, gemma[1][i])):
            for k, raw in enumerate(
                prior.proposals(doc, t, prob[t], values, weights, reads, g, 1)
            ):
                old = prior.combine(stacks[k], raw)
                past[j] += anchor.score(y[:, None], one, old) / 5
                updated = combine(stacks[k], raw, other[k])
                hashes.append(f.raw.digest(updated))
                if observer is not None:
                    observer(i, name, j, k, updated, y, one, w, masks, obs)
                if transform is not None:
                    updated = transform(obs, updated)
                gain[j] += anchor.score(y[:, None], one, updated) / 5
            assert k == 4
        np.testing.assert_array_equal(
            gain[0, [1, 2, 4, 5, 6, 7]], gain[1, [1, 2, 4, 5, 6, 7]]
        )
        for e, env in enumerate(risk.ENVS):
            sl = slice(128 * e, 128 * (e + 1))
            for store, values0 in ((rows, gain), (replay, past)):
                block = (values0[:, :, sl] * w[sl, :, None]).sum(-2)
                for part, mask in masks.items():
                    store[i][f"{env}/{name}/{part}"] = block[:, :, mask[sl]].mean(-1)
            for h in range(0, 128, 32):
                ids = slice(128 * e + h, 128 * e + h + 32)
                v = gain[:, :, ids].mean(-1)
                diff = (v[:, :1] - v[:, 1:]).reshape(16, 32, 9)
                s = risk.inc.s.score
                err = doc["error"][t, ids]
                r = s.joint.group(err, diff, w[ids]).T
                np.testing.assert_allclose(
                    r, s.checks.pairs(err, diff), rtol=0, atol=2e-14
                )
                jack[i, e, h : h + 32, t] = r.reshape(32, 2, 8)
        print(i, t, file=sys.stderr, flush=True)
    avg = {k: np.mean([row[k] for row in rows], axis=0) for k in rows[0]}
    error = max(
        float(
            abs(
                np.mean([r[k] for r in replay], axis=0)
                - np.array(base["means"][k])[[1, 3]]
            ).max()
        )
        for k in avg
    )
    assert error < 1e-12 and len(hashes) == 80
    return {
        "run": 5292,
        "source": LOCK,
        "registration": REG,
        "exploratory": True,
        "methods": NAMES,
        "arms": ARMS,
        "seeds": SEEDS,
        "draws": 20000,
        "predictions": hashes,
        "maxError": error,
        "means": {k: v.tolist() for k, v in avg.items()},
        "jack": jack.tolist(),
        **summarize(avg, jack),
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
