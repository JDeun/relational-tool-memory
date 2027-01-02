"""R1265. Read the original six learned shifts on top of alternate timing priors."""

import sys

import numpy as np
import rtm_trust_intervals as bounds
import torch

seal = bounds.seal
panel, b, digest, root = seal.panel, seal.b, seal.digest, seal.root
PATH = root / "rtm-autoresearch-1265-mixtures.json.gz"


def mixture(h):
    # A mixture of event distributions is not a mixture of conditional hazards.
    np.testing.assert_array_equal(h[0, 1], h[1, 1])
    onset = h[:, 0]
    survive = np.cumprod(1 - onset, axis=1)
    pmf = onset * np.c_[np.ones(2), survive[:, :-1]]
    return np.stack([panel.source.age.hazard(pmf.mean(0)), h[0, 1]])


def blend(z, scale):
    assert scale.min() > 0 and scale.shape == z.shape[:2]
    l = np.log(scale).cumsum(1)
    w = np.exp(l[0] - np.logaddexp(l[0], l[1]))
    return w[:, None, None] * z[0] + (1 - w[:, None, None]) * z[1], w


def extract(items, x):
    select = panel.source.plan.select
    h = panel.source.learn()[0][2:4]
    schedule = np.concatenate((h, mixture(h)[None]))
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    histories = []
    probs = []
    error = 0.0
    for i, item in enumerate(items):
        with panel.fresh.active(item["version"]):
            paths = select.initial_states(weights, item, i, item["matched"], 2)
            for j, (initial, rows, ledger) in enumerate(paths):
                m = select.state(initial)
                rows = [(a.numpy(), c.numpy(), t, q) for a, c, t, q in rows]
                assert len(rows) == 64 and len(ledger) == 8
                scale = np.zeros((3, 64))
                z = panel.source.age.filter_age(
                    (m.fixed + m.waiting).numpy(),
                    m.entry.sum(0)[0].numpy(),
                    rows,
                    ledger,
                    m.error,
                    schedule,
                    evidence_out=scale,
                )
                mixed, w = blend(z[:2], scale[:2])
                error = max(error, float(np.abs(mixed - z[2]).max()))
                assert error < 1e-10
                np.testing.assert_allclose(
                    z[1], 2 * x[i, j, :, 8:].reshape(64, 4, 2), atol=1e-10, rtol=0
                )
                histories.append(np.stack([z[0], mixed, z[:2].mean(0)]))
                probs.append(w)
        print(item["version"], len(histories), file=sys.stderr, flush=True)
    a = np.stack(histories).reshape(8, 32, 3, 64, 4, 2)
    return (
        dict(zip(("D", "M", "H"), np.moveaxis(a, 2, 0), strict=True)),
        np.array(probs),
        error,
    )


def forecast(z, s):
    # Use the same log odds multiplier on the mass of change having occurred.
    u = z[..., 0, :]
    v = z[..., 1:, :].sum(-2)
    w = np.exp(16 * np.asarray(s, dtype=np.float64).reshape(z.shape[:-2]))
    y = (u[..., 1] + w * v[..., 1]) / (u.sum(-1) + w * v.sum(-1))
    assert y.min() >= -1e-12 and y.max() <= 1 + 1e-12
    return y.clip(0, 1)


def signals(x, items):
    direct = panel.fixed.direct
    data = b.fresh.read(direct.PATH)
    assert digest(data) == panel.fixed.FROZEN
    out = {}
    for name, record in data["outputs"].items():
        fn = direct.model.linear if name == "time_linear" else direct.model.bilinear
        m, d, _ = direct.fit.inputs(x, "cpu", name == "time_reverse")
        w = torch.tensor(record["matrix"], dtype=torch.float32)
        s = (fn(m, d, w).sigmoid() - 0.5).numpy()
        assert not s[::64].any()
        out[name] = {"residual": s}
    for m in seal.MODELS:
        vals, check = seal.verify(m, b.fresh.read(seal.raw(1044, m)), seal.raw(1041, m))
        assert check["valid"]
        out[m] = vals
    orig = b.fresh.read(seal.FORECASTS)
    old = 2 * x[..., 8:].reshape(8, 32, 64, 4, 2)
    for name, s in out.items():
        ref = (
            orig[name]["predictions"]
            if name in orig
            else [e["predictions"][name] for e in items]
        )
        np.testing.assert_allclose(
            forecast(old, s["residual"]), ref, atol=1e-12, rtol=0
        )
    return out


def prepare():
    items, _, key = seal.load()
    assert key == bounds.LOCK
    x = np.array([e["x"] for e in items])
    states, p, error = extract(items, x)
    shifts = signals(x, items)
    outputs = {}
    checks = {}
    for name, z in states.items():
        base = z[..., 1].sum(-1).clip(0, 1)
        if name == "D":
            np.testing.assert_allclose(
                base,
                [e["predictions"]["age_duration"] for e in items],
                atol=1e-10,
                rtol=0,
            )
        outputs[name] = base.tolist()
        for label, v in shifts.items():
            pred = forecast(z, v["residual"])
            k = name + "_" + label
            outputs[k] = pred.tolist()
            if label in seal.MODELS:
                tests = {}
                for a in ("removed", "retracted", "currentOnly", "restored"):
                    expected = pred if a == "restored" else base
                    tests[a] = float(abs(forecast(z, v[a]) - expected).max())
                assert max(tests.values()) <= 1e-6
                checks[k] = tests
    assert len(outputs) == 21 and len(checks) == 9
    return {
        "run": 1265,
        "source": key,
        "maxError": error,
        "probD": p.tolist(),
        "checks": checks,
        "arms": outputs,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not PATH.exists()
    doc = prepare()
    b.fresh.write(PATH, doc)
    assert doc == b.fresh.read(PATH)
    print(digest(doc))
