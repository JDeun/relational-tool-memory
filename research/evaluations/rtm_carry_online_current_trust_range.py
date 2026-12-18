"""R2519–2524. Shared continuous trust on nested observable partitions, hindsight only."""

import json
import sys
from contextlib import redirect_stdout

import numpy as np
import rtm_carry_online_current_trust_monotone as prior
import torch

gate = prior.gate
train = prior.train
score = prior.score
SOURCE = "c1f736e6e6e39f08ee222a227d9ab9c2b6e29a7734fda84407a91d692b9f9264"
SIZES = {
    "common": 1,
    "recovery": 10,
    "response": 20,
    "cause": 40,
    "disagree": 80,
    "slot": 320,
}


def partitions(z, change, fault, wrong, stop, active, b, f):
    assert ((z >= 0) & (z <= 1)).all()
    assert ((stop >= 0) & (stop < 4)).all() and np.isin(wrong, [0, 1]).all()
    np.testing.assert_array_equal(f[~active], b[~active])
    code = np.zeros(z.shape, dtype=np.int64)
    keys = [code]
    for n, value in [
        (10, np.minimum((10 * z).astype(int), 9)),
        (2, wrong[..., None]),
        (2, fault > change),
        (2, (b - 0.5) * (f - 0.5) < 0),
        (4, stop[..., None]),
    ]:
        child = np.where(active, n * code + value, 0).astype(np.int64)
        np.testing.assert_array_equal(child // n, code)
        keys.append(child)
        code = child
    return dict(zip(SIZES, keys, strict=True))


def moments(key, n, b, d, y, w):
    err = y - b
    return np.stack(
        [
            np.bincount(key.ravel(), weights=(w * v).ravel(), minlength=n)
            for v in (err**2, err * d, d**2)
        ]
    )


def solve(parts, ref, axes):
    u, v, d = parts.transpose(1, 0, 2)
    num = axes @ v
    den = axes @ d
    alpha = np.divide(num, den, out=np.ones_like(num), where=den > 0).clip(0.0, 1.0)
    gain = ref - u.sum(-1) + 2 * alpha @ v.T - alpha**2 @ d.T
    dual = (axes * gain).sum(1)
    lower = gain.min(1)
    i = int(lower.argmax())
    j = int(dual.argmin())
    assert lower[i] <= dual[j] + 1e-12
    return {
        "lower": float(lower[i]),
        "upper": float(dual[j]),
        "witness": gain[i].tolist(),
        "dual": axes[j].tolist(),
        "weights": axes[i].tolist(),
        "alpha": alpha[i].tolist(),
        "single": gain.max(0).tolist(),
        "activeGroups": int((d.sum(0) > 0).sum()),
        "verdict": "possible"
        if lower[i] > 1e-12
        else "excluded"
        if dual[j] < -1e-12
        else "open",
    }


def prepare(replay):
    ctx = gate.joint.old.score.test.prepare(replay)
    z, _, _ = gate.load(prior.CENTER, ctx)
    with np.load(gate.centers.Z) as r, np.load(train.data.PATH) as src:
        change, fault = np.moveaxis(r["test_x"][..., 1, 3:5], -1, 0)
        mismatch = src["test_x"][..., 1, 3].astype(int)
    count, err = score.trial.prefix.audit(
        np.stack([z, change, fault], -1), ctx[1], ctx[2]
    )
    assert count > 0 and err < 1e-10
    early = ctx[4]["internal"]
    batches = []
    checks = {}
    for name, stop in (("alarm", early), ("fourth", np.full_like(early, 3))):
        _, _, active, b, f = gate.prev.inputs(replay, ctx, stop)
        wrong = mismatch[(*np.indices(stop.shape), stop)]
        keys = partitions(z, change, fault, wrong, stop, active, b, f)
        other = partitions(z, change, fault, 1 - wrong, stop, active, b, f)
        for k, a in keys.items():
            np.testing.assert_array_equal(a[~active], other[k][~active])
        num, diff = score.trial.prefix.audit(
            np.stack(list(keys.values()), -1), ctx[1], ctx[2]
        )
        assert num == count and diff == 0
        batches.append((name, b, f, keys))
        checks[name] = {"prefixes": num, "error": diff, "visible": int(active.sum())}
    return batches, checks


def report(replay):
    path = train.PATH.with_name("rtm-autoresearch-2518-monotone.json")
    assert gate.centers.model.sha(path) == SOURCE
    ref = json.loads(path.read_text())
    batches, checks = prepare(replay)
    y = score.trial.review.previous.score.prior.prev.source.direct.load()[3].reshape(
        384, 1, 64
    )
    loss, masks = score.trial.review.previous.risks(
        np.stack([a for _, b, f, _ in batches for a in (b, f)])
    )
    records = []
    names = []
    targets = []
    for i, (name, b, f, keys) in enumerate(batches):
        for phase in score.TARGET:
            tag = f"{name}/{phase}"
            names.append(tag)
            target = ref["details"][tag]["risk"]
            targets.append(target)
            mask = masks[phase].reshape(384, 64)
            w = mask[:, None, :] * train.W[None, :, None] / mask.sum()
            for j, p in enumerate((b, f)):
                risk = float((w * (p - y) ** 2).sum())
                np.testing.assert_allclose(
                    risk, loss[2 * i + j][masks[phase]].mean(), atol=1e-13, rtol=0
                )
                assert target <= risk + 1e-12
            records.append((b, f - b, keys, w))
    assert names == ref["order"]
    axes = prior.objectives()
    results = {}
    last = -np.inf
    for key, n in SIZES.items():
        parts = np.stack(
            [moments(group[key], n, b, d, y, w) for b, d, group, w in records]
        )
        r = solve(parts, np.array(targets), axes)
        assert r["upper"] >= last - 1e-12
        last = r["upper"]
        a = np.array(r["alpha"])
        actual = [
            t - float((w * (b + a[group[key]] * d - y) ** 2).sum())
            for t, (b, d, group, w) in zip(targets, records, strict=True)
        ]
        np.testing.assert_allclose(actual, r["witness"], rtol=0, atol=1e-12)
        results[key] = r
    return {
        "run": 2524,
        "source": SOURCE,
        "hindsight": True,
        "checks": checks,
        "order": names,
        "reference": targets,
        "objectives": len(axes),
        "results": results,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        out = report(score.trial.prior.replay())
    print(json.dumps(out, sort_keys=True, indent=2, allow_nan=False))
