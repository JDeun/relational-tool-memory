"""R5020–5027. Keep the same observations, add separate causal and outcome revisions."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_fixed_ceiling as prev

s = prev.game.s
t = prev.t
REG = "50e1f02be62c637b9c90dcc2c33cd9faf737fcd1"
ACTIONS = ("usual", "fast", "cause", "outcome", "fixed", "odds")
LOCK = "b5f32645dd59ed604d0bb64c13271341f317907b0f726d03c444b352b91aaf00"


def path(n, folder=t.ROOT):
    return t.path(f"{5020 + n}-causal-actions.npz", folder)


def events(doc, values, reply, sched):
    steps = doc["steps"]
    due = steps[:, 5] + 2
    later = steps[:, 6]
    now = np.arange(64)
    live = now >= due[:, None, None]
    refresh = (later > due)[:, None, None] & (now >= later[:, None, None])
    read = np.where(refresh, later[:, None, None], due[:, None, None])
    clock = np.where(live, read, now)
    assert (clock <= now).all()
    hit = ((doc["flips"] & 32) != 0)[..., None]
    prob = np.take_along_axis(np.where(hit, reply, 1 - reply), clock, axis=-1)
    prob = np.where(live, prob, 0.5)
    weight = s.old.odds.odds(prob)
    p, q, ab, ba = [doc[k][sched] for k in ("one", "two", "ab", "ba")]
    fixed = ab + 0.8 * (q - ab)
    short = values[1, :, sched]
    fast = np.clip(p + (short[1] - short[0]), 0, 1)
    acts = np.stack([q, fast, ba, ab, fixed, p + weight * (fixed - p)], -1)
    d = np.where(live[..., None], acts - p[..., None], 0.0)
    assert np.isfinite(d).all() and not np.where(live[..., None], 0, d).any()
    assert np.min(p[..., None] + d) >= -1e-10 and np.max(p[..., None] + d) <= 1 + 1e-10
    assert abs(d[..., 4] - 0.2 * d[..., 3] - 0.8 * d[..., 0]).max() < 1e-14
    n, err = s.head.protocol.duration.factor.panel.prefix.audit(d, steps, doc["flips"])
    assert n > 0 and err < 1e-8
    w = doc["prob"][sched]
    h, f, k = np.where((w[..., None] > 0) & (d != 0).any(-1))
    changed = d[h, f, k]
    agree = ((changed[:, 0] > 0) & (changed[:, 1] > 0)) | (
        (changed[:, 0] < 0) & (changed[:, 1] < 0)
    )
    seen = (steps[h] <= k[:, None]).sum(1) > (steps[h] <= due[h, None]).sum(1)
    groups = 4 * (~agree) + 2 * hit[h, f, 0] + seen
    assert (k >= due[h]).all()
    return h, f, k, groups, changed, err


def matrices(doc, y, masks, values, reply, keys, original, split=None):
    count = 8 if split is None else 16
    b = np.zeros((2, count, 24, 3, 8, 4, len(ACTIONS)))
    c = np.zeros_like(b)
    actual = np.zeros((len(keys), len(ACTIONS)))
    prefix = 0.0
    for sched, name in enumerate(s.old.forecast.SCHEDULES):
        h, f, k, group, d, e = events(doc, values, reply[sched], sched)
        if split is not None:
            extra, err = split(doc, sched)
            group = group + 8 * extra[h, f, k].astype(int)
            e = max(e, err)
        prefix = max(prefix, e)
        w = doc["prob"][sched, h, f]
        err = y[h, k] - doc["one"][sched, h, f, k]
        pos = []
        weights = []
        for j, env in enumerate(s.old.ENVS):
            for key, mask in masks.items():
                pos.append(keys.index(f"{env}/{name}/{key}"))
                weights.append(
                    w
                    * mask[h, k]
                    * (h // 128 == j)
                    / mask[j * 128 : (j + 1) * 128].sum()
                )
        weights = np.stack(weights)
        actual[pos] = weights @ (err[:, None] ** 2 - (err[:, None] - d) ** 2)
        for x, z, pe in s.origin.axes(doc, sched, reply[sched]):
            prefix = max(prefix, pe)
            for g in range(count):
                use = group == g
                if not use.any():
                    continue
                ix = (slice(None), slice(None), h[use], f[use], k[use])
                u, v = x[ix], z[ix]
                for mode in range(2):
                    if mode:
                        u = v = (u + v) * 0.5
                    corners = np.stack(
                        [(1 - u) * (1 - v), (1 - u) * v, u * (1 - v), u * v], axis=-2
                    )
                    assert abs(corners.sum(-2) - 1).max() < 1e-14
                    mat = corners.reshape(-1, len(u[0, 0]))
                    for target, features, wt in (
                        (b, mat, 2 * err[use, None] * d[use]),
                        (c, mat**2, d[use] ** 2),
                    ):
                        proj = features @ (weights[:, use, None] * wt).transpose(
                            1, 0, 2
                        ).reshape(len(wt), -1)
                        block = proj.reshape(3, 8, 4, 12, 6).transpose(3, 0, 1, 2, 4)
                        target[mode, g, pos] += block / 5
    assert (
        prefix < 1e-8 and np.isfinite(b).all() and np.isfinite(c).all() and c.min() >= 0
    )
    totals = b if split is None else b[:, :8] + b[:, 8:]
    projection = float(abs(totals[..., :2].reshape(original.shape) - original).max())
    assert projection < 1e-14, projection
    # The corrected indicator always lands on a vertex, so cross-corner terms vanish.
    restored = (b - c).sum((1, -2))[:, :, :, t.METHODS.index("corrected")]
    error = float(abs(restored - actual[None, :, None, :]).max())
    assert error < 1e-14, error
    return b, c, actual, prefix, projection, error


def collect(i, doc, y, masks, ref, folder, held=False):
    n = i + 4 * int(held)
    dest = path(n, folder)
    assert not dest.exists()
    source = s.transfer.duration.path(i) if held else s.head.protocol.duration.path(i)
    assert t.sha(source) == ref["hash"]
    with np.load(source) as z:
        values = z["values"]
    reply, _ = (s.transfer.trial.forecast if held else s.old).inputs(i, doc)
    with np.load(s.path(n)) as z:
        assert str(z["duration"]) == ref["hash"]
        keys = z["keys"].tolist()
        original = z["b"]
    b, c, actual, prefix, projection, error = matrices(
        doc, y, masks, values, reply, keys, original
    )
    np.savez_compressed(
        dest,
        run=5020 + n,
        registration=REG,
        source=t.sha(s.path(n)),
        actions=ACTIONS,
        groups=s.GROUPS,
        keys=keys,
        arms=t.ARMS,
        modes=t.MODES,
        methods=t.METHODS,
        b=b,
        c=c,
        actual=actual,
        prefix=prefix,
        projection=projection,
        error=error,
    )
    print(n, t.sha(dest), projection, error, prefix, flush=True)


def build(folder):
    assert t.sha(t.path("5019-fixed-ceiling.json")) == LOCK
    assert t.sha(t.path("5017-paired-guards.json")) == prev.LOCK
    baseline = json.loads(t.path("5017-paired-guards.json").read_text())
    prev.game.load(t.ROOT)
    with patch.object(s.origin, "collect", collect):
        s.origin.build(folder)
    docs, labels = s.transfer.archive()
    for i, (doc, (y, masks)) in enumerate(zip(docs, labels, strict=True)):
        collect(i, doc, y, masks, s.transfer.duration.check(i, t.ROOT), folder, True)
    results = []
    for n in range(8):
        with np.load(path(n, folder)) as z:
            results.append(z["actual"][:, 4 + int(n >= 4)])
    err = float(
        abs(
            np.stack(results).reshape(2, 4, 24).mean(1).ravel() - baseline["fixed"]
        ).max()
    )
    assert err < 1e-14, err
    print("fixed", err, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--folder", type=Path, required=True)
    if not __debug__:
        p.error("Assertions required")
    s.head.torch.set_num_threads(1)
    build(p.parse_args().folder)
