"""R1658. Audit yesterday's readout against the next observed evidence, before forecasting."""

import sys

import numpy as np
import rtm_trust_blocks as blocks
import rtm_trust_mixture as mix
import torch

seal, panel, b = mix.seal, mix.panel, mix.b
PATH = seal.root / "rtm-autoresearch-1658-reliability.npz"
PARENT = "24201696e7356199ae28980a2fb4f14ce58972e6c6f95a4bc28de604a2e76a3d"
START = np.array([0.5, 0.25, 0.25])
MODES = ("audit", "constant", "persist", "lag", "inverse")
PRIMARY = "qwen-2b"


def previous(args, ledger, h):
    """q[t] concerns an event by t-1, excluding new starts at t."""
    first, prior, rows, error = args
    age = panel.source.age
    ev = np.empty((1, len(rows)))
    z = age.filter_age(first, prior, rows, ledger, error, h[None], evidence_out=ev)[0]
    before = first.copy()
    q = np.empty(len(rows))
    for t, row in enumerate(rows):
        obs, base, same = age.decode(row, ledger.get(t), error)
        rate = h[0, t - 1] if t else 0.0
        # A fresh change uses a new rule. A fresh fault retains the old
        # rule for both execution and confirmation, but not inspection.
        temp = (prior @ obs).sum()
        fresh = 0.5 * rate * temp * (same * before.sum() + before @ base.sum(1))
        before = before * (1 - rate) * same * obs.sum(1) / ev[0, t]
        q[t] = 1 - before.sum() - fresh / ev[0, t]
    np.testing.assert_allclose(before.sum(), z[-1, 0].sum(), atol=1e-12, rtol=0)
    assert q.min() >= -1e-12 and q.max() <= 1 + 1e-12 and abs(q[0]) < 1e-12
    q[0] = 0
    return z, q.clip(0, 1)


def extract(items):
    select = panel.source.plan.select
    h = panel.source.learn()[0][2]
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    records = []
    diffs = []
    for i, item in enumerate(items):
        with panel.fresh.active(item["version"]):
            paths = select.initial_states(weights, item, i, item["matched"], 2)
            for j, (initial, rows, ledger) in enumerate(paths):
                m = select.state(initial)
                args = (
                    (m.fixed + m.waiting).numpy(),
                    m.entry.sum(0)[0].numpy(),
                    [(a.numpy(), c.numpy(), t, r) for a, c, t, r in rows],
                    m.error,
                )
                assert len(rows) == 64 and len(ledger) == 8
                z, q = previous(args, ledger, h)
                ref = {
                    "steps": list(ledger),
                    "replies": list(ledger.values()),
                    "joint": z,
                }
                # Independently condition on whether a transition took place
                # before each of the three R1653 block boundaries.
                for t in blocks.CUTS:
                    a = np.asarray(blocks.block(args, h, ref, t)["mass"])
                    diffs.append(abs(q[t] - a[0, 1].sum()))
                records.append((z, q))
        print(item["version"], len(records), max(diffs), file=sys.stderr, flush=True)
    assert len(records) == 256 and max(diffs) < 1e-10
    z, q = map(np.stack, zip(*records, strict=True))
    return z, q, max(diffs)


def audit(z, q, signal):
    """Batch first. q[t] and the receipt at t can score only the prior signal."""
    s = np.asarray(signal, dtype=np.float64).reshape(q.shape)
    assert z.shape == (*q.shape, 4, 2) and not s[:, 0].any()
    p = z[:, :, 1:].sum((2, 3))
    d = 16 * s[..., None] * np.array([1.0, 0.0, -1.0])
    a = np.expm1(d[:, :-1])
    ratio = (1 + q[:, 1:, None] * a) / (1 + p[:, :-1, None] * a)
    assert np.isfinite(ratio).all() and ratio.min() > 0
    init = np.broadcast_to(START, (*s.shape, 3))

    def update(lr, reset):
        w = init.copy()
        for t in range(1, s.shape[1]):
            raw = w[:, t - 1] * lr[:, t - 1]
            w[:, t] = (1 - reset) * (raw / raw.sum(1, keepdims=True)) + reset * START
        return w

    w = update(ratio, 1 / 16)
    gates = {
        "audit": w,
        "constant": init,
        "persist": update(ratio, 0.0),
        "lag": np.concatenate([init[:, :1], w[:, :-1]], axis=1),
        "inverse": update(ratio[..., ::-1], 1 / 16),
    }
    arms = np.stack([mix.forecast(z, v) for v in (s, np.zeros_like(s), -s)], axis=-1)
    preds = {k: (a * arms).sum(-1) for k, a in gates.items()}
    assert tuple(preds) == MODES
    return preds, w, arms


def parent():
    doc = b.fresh.read(mix.PATH)
    assert mix.digest(doc) == PARENT and doc["source"] == mix.bounds.LOCK
    return {k: np.array(v) for k, v in doc["arms"].items()}


def prepare():
    items, _, key = seal.load()
    assert key == mix.bounds.LOCK
    old = parent()
    signals = mix.signals(np.array([e["x"] for e in items]), items)
    z, q, error = extract(items)
    preds = []
    weights = []
    for m, v in signals.items():
        a, w, arms = audit(z, q, v["residual"])
        np.testing.assert_allclose(
            arms[:, :, 0], old["D_" + m].reshape(256, 64), atol=1e-10, rtol=0
        )
        np.testing.assert_allclose(
            arms[:, :, 1], old["D"].reshape(256, 64), atol=1e-10, rtol=0
        )
        if m in seal.MODELS:
            for mode in ("removed", "currentOnly", "retracted", "restored"):
                other, _, _ = audit(z, q, v[mode])
                for name in MODES:
                    target = a[name] if mode == "restored" else arms[:, :, 1]
                    np.testing.assert_allclose(other[name], target, atol=1e-6, rtol=0)
        preds.append(np.stack(list(a.values())))
        weights.append(w)
    arr = np.stack(preds)
    assert arr.shape == (6, 5, 256, 64) and 0 <= arr.min() <= arr.max() <= 1 + 1e-12
    return {
        "source": np.array(key),
        "parent": np.array(PARENT),
        "readers": np.array(list(signals)),
        "modes": np.array(MODES),
        "forecasts": arr,
        "weights": np.stack(weights),
        "q": q,
        "splitError": np.array(error),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    doc = prepare()
    if not PATH.exists():
        with PATH.open("xb") as f:
            np.savez_compressed(f, **doc)
    with np.load(PATH, allow_pickle=False) as f:
        assert set(f.files) == set(doc)
        for k, v in doc.items():
            np.testing.assert_array_equal(f[k], v)
    print(seal.sha(PATH))
