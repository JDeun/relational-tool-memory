"""R5340. Compare direct duration updates with and without a new check."""

import json

import numpy as np
import rtm_carry_online_budget_duration_evidence as evidence
import rtm_carry_online_budget_short_rematch as matching
import rtm_carry_online_budget_two_gain as local
import torch

from research.runtime.rtm_duration_update import choices

REG = "5094fb060e5dc65e36e9c885a05f1118ed17ebdd"
LOCK = "40fdd794ea7cace2a1a820677676ac9e234f8535da71ed19e71b7d5efacd6254"
NAMES = ("update", "frozen", "equal", "short", "F", "odds", "first", "mixture")
prior, risk, f = local.prior, local.risk, local.f
WINDOWS = local.joint.bound.WINDOWS


def reference():
    source = f.ROOT / "rtm-autoresearch-5331-two-gain.json"
    assert f.pred.sha(source) == LOCK
    return json.loads(source.read_text())


def panel(run, folder):
    module, i = evidence.source(run)
    path = evidence.path(run, folder)
    with np.load(path) as ar:
        assert ar["run"] == run and ar["registration"] == evidence.REG
        assert ar["source"] == evidence.LOCKS[run - 5332] and max(ar["errors"]) < 1e-10
        ratio, mixed = ar["logRatio"], ar["mixed"]
        assert ratio.shape == mixed.shape == (2, 2, 256, 9, 64)
        assert np.isfinite(ratio).all() and np.isfinite(mixed).all()
        weights = evidence.weight(ratio)
        diff = abs(weights[1] - weights[0])
        assert (diff > 1e-6).sum() == ar["changed"] and diff.max() == ar["maximum"]
    return module.verify(i), weights, mixed, f.pred.sha(path)


def predict(data, t, obs):
    values, weights, mixed, _ = data
    h, b, q = obs[0]
    long, short = values[:, :, t][:, :, h, b, q]
    w = weights[:, t][:, h, b, q]
    mix = mixed[:, t][:, h, b, q]
    np.testing.assert_allclose((1 - w) * long + w * short, mix, atol=1e-10, rtol=0)
    out = choices(obs[5], obs[3][:, 8], obs[4], long, short, w)
    expected = np.clip(obs[5] + (mix[1] - mix[0]) - (long[1] - long[0]), 0, 1)
    np.testing.assert_allclose(out[0], expected, atol=1e-10, rtol=0)
    assert out.min() >= -1e-12 and out.max() <= 1 + 1e-12
    return out


def accumulate(w, ix, masks, gain):
    h, b, q = ix
    assert w.shape == (128, 9) and (w >= 0).all()
    np.testing.assert_allclose(w.reshape(4, -1).sum(1), 16, rtol=0, atol=1e-10)
    weighted = gain * w[h, b]
    blocks = np.stack(
        [np.bincount(h // 32, weights=v, minlength=4) for v in weighted], 1
    ) / (16 * 64)
    sums = masks[:, h, q].astype(float) @ weighted.T
    counts = masks.sum(2) @ w.sum(1)
    return blocks, sums, counts


def score(train, folder, old, *, additional=None):
    src = risk.load(train)
    assert src[-1] == old["train" if train else "test"]
    blocks, sums, counts, hashes = {}, {}, {}, []
    for i, t, name, doc, (y, masks), _, obs in risk.panels(train, src):
        if t == 0:
            assert i == len(hashes)
            data = panel((5332 if train else 5336) + i, folder)
            hashes.append(data[-1])
        pred = predict(data, t, obs)
        h, b, q = obs[0]
        target = y[h, q]
        gain = (pred[6] - target) ** 2 - (pred - target) ** 2
        if additional is not None:
            gain = np.concatenate([gain, additional(data, t, obs, target)], axis=0)
        for e, env in enumerate(risk.ENVS):
            key = env + "/" + name + "/initial"
            # Recover the original matched paths without refitting the unused order scorers.
            w = doc["prob"][t, 128 * e : 128 * (e + 1)]
            err = doc["error"][t, 128 * e : 128 * (e + 1)]
            for start in range(0, 128, 32):
                sl = slice(start, start + 32)
                expected = matching.allocation(err[sl]).sum(1) / 31
                np.testing.assert_allclose(w[sl], expected, atol=1e-14, rtol=0)
            v = h // 128 == e
            windows = np.stack([masks[k][128 * e : 128 * (e + 1)] for k in WINDOWS])
            block, parts, n = accumulate(
                w, (h[v] % 128, b[v], q[v]), windows, gain[:, v]
            )
            blocks.setdefault(key, []).extend(block.tolist())
            sums.setdefault(key, np.zeros_like(parts))[:] += parts
            counts.setdefault(key, np.zeros_like(n))[:] += n
    error = 0.0
    gains = {}
    assert len(hashes) == len(blocks) == 4
    for k, v in blocks.items():
        assert (counts[k] > 0).all()
        g = sums[k] / counts[k][:, None]
        error = max(error, float(abs(g[0] - np.mean(v, axis=0)).max()))
        if not train:
            original = np.asarray(old["blocks"][k])[..., [13, 12, 11]]
            error = max(
                error, float(abs(original - np.asarray(v)[:, None, None, 4:7]).max())
            )
        gains[k] = g.tolist()
    assert error < 1e-12, error
    return {
        "source": src[-1],
        "hashes": hashes,
        "blocks": blocks,
        "gains": gains,
        "counts": {k: v.tolist() for k, v in counts.items()},
        "error": error,
    }


def compare(test):
    names = [[e + "/" + s + "/initial" for s in f.SCHEDULES] for e in risk.ENVS]
    x = np.stack([[test["blocks"][k] for k in row] for row in names])
    x = x.transpose(0, 2, 1, 3).reshape(2, 4, 4, 2, 8)
    avg, se, ok, c = prior.simultaneous(x[..., :1] - x[..., 1:])
    assert avg.size == 28
    results = {}
    for e, row in enumerate(names):
        for t, k in enumerate(row):
            results[k] = {}
            for j, m in enumerate(NAMES[1:]):
                ix = e, t, j
                a, d = avg[ix], c * se[ix]
                results[k][m] = [
                    float(a),
                    float(a - d) if ok[ix] else None,
                    float(a + d) if ok[ix] else None,
                ]
    wins = int((ok & (avg > c * se)).sum())
    losses = [
        [k, w]
        for k, v in test["gains"].items()
        for w, r in zip(WINDOWS[1:], v[1:], strict=True)
        if r[0] < -1e-12
    ]
    return {
        "results": results,
        "critical": c,
        "wins": wins,
        "losses": losses,
        "pass": wins == 28 and not losses,
    }


def report(folder=evidence.ROOT):
    old = reference()
    train = score(True, folder, old)
    test = score(False, folder, old)
    return {
        "run": 5340,
        "registration": REG,
        "previous": LOCK,
        "methods": NAMES,
        "windows": WINDOWS,
        "exploratory": True,
        "seeds": prior.partial.SEEDS,
        "draws": prior.partial.DRAWS,
        "train": train,
        "test": test,
        **compare(test),
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
