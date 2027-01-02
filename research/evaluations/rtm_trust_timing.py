"""R1248–49. Time transfer on the pre-existing signed observation panel."""

import argparse
import sys

import numpy as np
import rtm_age_panel_seal as seal
import rtm_trust_agreement_score as held
import rtm_trust_status as tagged
import torch

trial, family = held.task.trial, held.study
panel, root, b, digest = seal.panel, seal.root, seal.b, seal.digest
DIRECT = root / "rtm-autoresearch-1248-time.json.gz"
INTERNAL = root / "rtm-autoresearch-1249-time.json.gz"
INDEX = np.array(tagged.CUTS) - 1


def extract(items, x):
    select = panel.source.plan.select
    rates, _ = panel.source.learn()
    h = rates[3]
    freq = panel.evidence.freq.cumulative(h[0])
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    out = []
    for i, item in enumerate(items):
        with panel.fresh.active(item["version"]):
            iterator = select.initial_states(weights, item, i, item["matched"], 2)
            for j, (initial, rows, ledger) in enumerate(iterator):
                m = select.state(initial)
                first = (m.fixed + m.waiting).numpy()
                prior = m.entry.sum(0)[0].numpy()
                rows = [(a.numpy(), c.numpy(), t, q) for a, c, t, q in rows]
                assert len(ledger) == 8 and len(rows) == 64
                joint = panel.source.age.filter_age(
                    first, prior, rows, ledger, m.error, h[None]
                )[0]
                enc = panel.fixed.direct.data.encode(joint[None], freq)[0]
                np.testing.assert_allclose(enc, x[i, j], atol=1e-10, rtol=0)
                ref = {
                    "steps": list(ledger),
                    "replies": list(ledger.values()),
                    "joint": joint,
                }
                out.append(
                    [
                        tagged.propagate((first, prior, rows, m.error), h, ref, t)
                        for t in tagged.CUTS
                    ]
                )
        print(item["version"], len(out), file=sys.stderr, flush=True)
    a = np.array(out)
    assert a.shape == (256, 3, 16, 4, 4, 2)
    return a


def read_four(x, record, name):
    m, d, _ = trial.fit.inputs(
        x.reshape(-1, 16).tolist(), "cpu", name == "four_reverse"
    )
    w = torch.tensor(record["matrix"], dtype=m.dtype)
    model = trial.internal.direct.model
    if name == "four_columns":
        logits = (2 * d[::4] @ w).reshape(-1, 4, 2).sum(-1)
    else:
        read = model.linear if name == "four_linear" else model.bilinear
        logits = read(m, d, w)
    return (
        trial.fit.weights((logits.sigmoid() - 0.5).double()).numpy().reshape(-1, 3, 4)
    )


def state_weights(x):
    a, before = b.fresh.read(trial.path(None)), b.fresh.read(family.PATH)
    assert digest(a) == held.baseline.DIRECT and digest(before) == held.LOCK
    source = np.asarray(trial.inputs()["held"]["x"])

    def build(data):
        weights = {name: read_four(data, row, name) for name, row in a["meta"].items()}
        others = np.stack(
            [read_four(data, before["meta"][str(i)], "four_bilinear") for i in range(4)]
        )
        return weights | family.combine(others)

    for name, v in build(source).items():
        record = (a["forecasts"] | before["forecasts"])[name]
        np.testing.assert_allclose(v, record["log"], rtol=0, atol=1e-10)
    return build(x[:, :, INDEX])


def event(delta):
    s = np.asarray(delta).reshape(256, 64)[:, INDEX]
    assert np.isfinite(s).all() and abs(s).max() <= 1
    return np.stack((np.zeros_like(s), s, s, s), 2) * 16


def classic(x, items):
    parent = b.fresh.read(seal.fixed.direct.PATH)
    assert digest(parent) == seal.fixed.FROZEN
    out = {}
    for name, entry in parent["outputs"].items():
        m, d, _ = seal.fixed.direct.fit.inputs(x, "cpu", name == "time_reverse")
        reader = seal.fixed.direct.model
        fn = reader.linear if name == "time_linear" else reader.bilinear
        delta = (
            fn(m, d, torch.tensor(entry["matrix"], dtype=m.dtype)).sigmoid() - 0.5
        ).numpy()
        original = panel.forecast(x, delta)
        np.testing.assert_allclose(
            original, [item["predictions"][name] for item in items], atol=1e-10, rtol=0
        )
        out["block_" + name] = event(delta)
    return out


def pack(z):
    tool = z[:, :, :, 1].sum(-1).clip(0, 1)
    c, f = z[:, :, 1:3].sum(-1).transpose(2, 0, 1)
    cause = np.divide(c, c + f, out=np.full_like(c, 0.5), where=c + f > 0)
    return np.stack([tool, cause], -1).reshape(8, 32, 64, 2)


def update(z, mass, log):
    assert log.shape == (256, 3, 4)
    u = np.einsum("ijkabc,ija->ijkbc", mass, np.exp(log))
    q = z.copy()
    q[:, 16:] = (u / u.sum((-1, -2), keepdims=True)).reshape(256, 48, 4, 2)
    np.testing.assert_array_equal(q[:, :16], z[:, :16])
    return pack(q)


def neutral(x, ref, mass):
    z = (2 * x[..., 8:]).reshape(256, 64, 4, 2)
    np.testing.assert_allclose(pack(z)[..., 0], ref, atol=1e-12, rtol=0)
    np.testing.assert_allclose(
        update(z, mass, np.zeros((256, 3, 4))), pack(z), atol=1e-10, rtol=0
    )
    return z


def direct():
    doc, items, x, base = seal.inputs()
    mass = extract(items, x)
    z = neutral(x, base, mass)
    actions = state_weights(x) | classic(x, items)
    assert len(actions) == 14
    return {
        "run": 1248,
        "obs": digest(doc),
        "mass": mass.tolist(),
        "baseline": pack(z).tolist(),
        "matrices": [held.baseline.DIRECT, held.LOCK, seal.fixed.FROZEN],
        "arms": {k: update(z, mass, w).tolist() for k, w in actions.items()},
    }


def internal(data, models, key):
    doc, _, x, base = seal.inputs()
    assert data["obs"] == digest(doc)
    mass = np.array(data["mass"])
    z = neutral(x, base, mass)
    arms, proofs = {}, {}
    for m in seal.MODELS:
        raw = seal.raw(1044, m)
        vals, meta = seal.verify(m, b.fresh.read(raw), seal.raw(1041, m))
        assert meta["valid"] and models[m]["valid"]
        output = update(z, mass, event(vals["residual"]))
        errors = {}
        for k in ("removed", "retracted", "currentOnly", "restored"):
            pred = update(z, mass, event(vals[k]))
            target = output if k == "restored" else pack(z)
            errors[k] = float(abs(pred - target).max())
        assert max(errors.values()) <= 1e-6
        proofs[m] = {"sha": seal.sha(raw), "errors": errors}
        arms[m] = output.tolist()
    return {
        "run": 1249,
        "main": key,
        "direct": digest(data),
        "proofs": proofs,
        "arms": arms,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser()
    p.add_argument("--internal", action="store_true")
    args = p.parse_args()
    dest = INTERNAL if args.internal else DIRECT
    assert not dest.exists() and not any(
        seal.target(v).exists() for v in panel.VERSIONS
    )
    if args.internal:
        _, models, key = seal.load()
        doc = internal(b.fresh.read(DIRECT), models, key)
    else:
        doc = direct()
    b.fresh.write(dest, doc)
    print(digest(doc))
