"""R1343. Evaluate evidence for one record without a provenance flag."""

import sys

import numpy as np
import rtm_trust_joint_decompose as diag
import torch

trial = diag.trial
tx, b, digest = trial.tx, trial.b, trial.digest
panel = tx.panel
PATH = tx.trial.root / "rtm-autoresearch-1343-blind.json.gz"
LOCK = "bfa2dd635c659a77ee523e366b4191de2874974b3e2227e6c0663aa3200ed6ba"
PRIMARY = "posterior"


def policies(delta):
    log = np.cumsum(delta, axis=-1)
    q = np.exp(-np.logaddexp(0.0, -log))
    half = np.full_like(q, 0.5)
    lag = np.concatenate([half[..., :1], q[..., :-1]], axis=-1)
    state = half.copy()
    for t in range(q.shape[-1]):
        state[..., t] = np.where(
            q[..., t] <= 0.2,
            0.0,
            np.where(q[..., t] >= 0.8, 1.0, state[..., t - 1] if t else 0.5),
        )
    return {
        PRIMARY: q,
        "lag": lag,
        "half": half,
        "force": np.ones_like(q),
        "ignore": np.zeros_like(q),
        "tempered": np.exp(-np.logaddexp(0.0, -0.5 * log)),
        "binary": (q >= 0.5).astype(float),
        "hysteresis": state,
    }


def replay(initial, rows, ledger, h):
    m = panel.source.plan.select.state(initial)
    return (
        (m.fixed + m.waiting).numpy(),
        m.entry.sum(0)[0].numpy(),
        [(a.numpy(), c.numpy(), t, q) for a, c, t, q in rows],
        ledger,
        m.error,
        h,
    )


def apply(first, prior, rows, ledger, error, h):
    scale = np.empty((1, len(rows)))
    z = panel.source.age.filter_age(
        first, prior, rows, ledger, error, h, evidence_out=scale
    )
    assert scale.min() > 0 and np.isfinite(scale).all()
    return z[0], np.log(scale[0])


def case(on, off, cut):
    np.testing.assert_array_equal(on[1], off[1])
    assert on[3] == off[3] and on[4] == off[4] and len(on[3]) == 8
    for a, c in zip(on[2], off[2], strict=True):
        assert a[2:] == c[2:]
        for x, y in zip(a[:2], c[:2], strict=True):
            np.testing.assert_array_equal(x, y)
    za, la = apply(*on)
    zb, lb = apply(*off)
    delta = la - lb
    w = policies(delta)[PRIMARY][:, None, None]
    prior = (on[0] + off[0]) / 2
    combined, _ = apply(prior, *on[1:])
    drift = float(np.max(np.abs(w * za + (1 - w) * zb - combined)))
    assert drift <= 1e-10
    for stream, z, ev in ((on, za, la), (off, zb, lb)):
        first, start, rows, ledger, error, h = stream
        check, log = apply(
            first,
            start,
            rows[:cut],
            {i: r for i, r in ledger.items() if i < cut},
            error,
            h,
        )
        np.testing.assert_allclose(check, z[:cut], atol=1e-12, rtol=0)
        np.testing.assert_allclose(log, ev[:cut], atol=1e-12, rtol=0)
    return np.stack([za[:, :, 1].sum(1), zb[:, :, 1].sum(1), delta]), drift


def history(data, i, h, weights):
    select = panel.source.plan.select

    def streams(flag):
        paths = select.initial_states(weights, {"data": data}, i, [flag] * 32, 2)
        return [replay(*z, h) for z in paths]

    on = streams(True)
    off = streams(False)
    assert len(on) == len(off) == 32
    return [
        case(a, c, 1 + (i * 32 + j) % 63)
        for j, (a, c) in enumerate(zip(on, off, strict=True))
    ]


def prepare():
    doc = b.fresh.read(tx.trial.PATH)
    assert digest(doc) == LOCK
    h = panel.source.learn()[0][3:4]
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    rows = []
    for i, item in enumerate(doc["entries"]):
        with tx.trial.fresh.active(item["version"]):
            rows.extend(history(item["data"], i, h, weights))
        print(item["version"], len(rows), file=sys.stderr, flush=True)
    data, drift = zip(*rows, strict=True)
    on, off, delta = np.moveaxis(np.asarray(data).reshape(8, 32, 3, 64), 2, 0)
    on, off = on.clip(0, 1), off.clip(0, 1)
    np.testing.assert_allclose(
        on, [v["force"] for v in doc["entries"]], rtol=0, atol=1e-10
    )
    np.testing.assert_allclose(
        off, [v["predictions"]["ignore"] for v in doc["entries"]], rtol=0, atol=1e-10
    )
    weights = policies(delta)
    return {
        "run": 1343,
        "observations": LOCK,
        "error": max(drift),
        "delta": delta.tolist(),
        "weight": weights[PRIMARY].tolist(),
        "predictions": {
            k: (w * on + (1 - w) * off).tolist() for k, w in weights.items()
        },
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    doc = prepare()
    if not PATH.exists():
        b.fresh.write(PATH, doc)
    assert b.fresh.read(PATH) == doc
    print(digest(doc), doc["error"])
