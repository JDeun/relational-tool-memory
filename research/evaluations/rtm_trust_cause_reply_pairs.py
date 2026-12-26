"""R1704. Paired genuine, flipped, and omitted latest replies on R1116."""

import json
from time import perf_counter

import numpy as np
import rtm_trust_cause_reply_fractions as base
import rtm_trust_cause_transfer as source
import torch

timing = source.timing
panel = timing.panel.panel
PATH = timing.root / "rtm-autoresearch-1704-pairs.npz"
TIMES = timing.root / "rtm-autoresearch-1704-times.json"


def mixture(ev, states):
    # Compute weights for the two possible replies, including their arrival.
    assert ev.shape == (3, states.shape[1]) and states.shape[0] == 3
    assert (ev > 0).all() and np.isfinite(ev).all()
    w = np.cumprod(ev[:2] / ev[2], axis=1)
    np.testing.assert_allclose(w.sum(0), 1, atol=1e-10, rtol=0)
    np.testing.assert_allclose(
        (w[..., None, None] * states[:2]).sum(0), states[2], atol=1e-10, rtol=0
    )
    return w


def replay(args, ledger, h, ref):
    first, prior, rows, error = args

    def read(end, answers):
        ev = np.empty((1, end))
        z = panel.source.age.filter_age(
            first, prior, rows[:end], answers, error, h, evidence_out=ev
        )[0]
        return z, ev[0]

    n = len(rows)
    steps = sorted(ledger)
    assert n == 64 and len(steps) == 8
    original, ef = read(n, ledger)
    np.testing.assert_allclose(original[..., 1].sum(-1), ref, atol=1e-10, rtol=0)
    z = np.stack([original] * 3)
    w = np.zeros((2, n))
    latest = np.full(n, -1, dtype=int)
    for t, end in zip(steps, steps[1:] + [n], strict=True):
        prefix = {s: b for s, b in ledger.items() if s < t}
        flipped = prefix | {t: 1 - ledger[t]}
        alt, ea = read(end, flipped)
        omit, em = read(end, prefix)
        restored, er = read(end, flipped | {t: ledger[t]})
        future = {s: 1 - b for s, b in ledger.items() if s >= end}
        reverse, eb = read(n, flipped | future)
        for v, q in (
            (alt[:t], original[:t]),
            (omit[:t], original[:t]),
            (restored, original[:end]),
            (reverse[:end], alt),
            (er, ef[:end]),
            (eb[:end], ea),
        ):
            np.testing.assert_allclose(v, q, atol=1e-10, rtol=0)
        latest[t:end] = t
        z[1, t:end] = alt[t:]
        z[2, t:end] = omit[t:]
        w[:, t:end] = mixture(np.stack([ef[t:end], ea[t:], em[t:]]), z[:, t:end])
    return latest, z, w


def prepare():
    items, _, key = timing.load()
    assert key == source.SOURCE
    h, train = panel.source.learn()
    assert train == panel.b.fresh.read(panel.fixed.direct.data.PATH)["training"]
    weights = panel.b.decoder.RevisionWeights.load(panel.b.decoder.plan.WEIGHTS)
    select = panel.source.plan.select
    records = []
    for i, item in enumerate(items):
        ref = np.asarray(item["predictions"]["age_both"])
        with timing.panel.fresh.active(item["version"]):
            rows = select.initial_states(weights, item, i, item["matched"], 2)
            for j, (initial, obs, ledger) in enumerate(rows):
                m = select.state(initial)
                args = (
                    (m.fixed + m.waiting).numpy(),
                    m.entry.sum(0)[0].numpy(),
                    [(a.numpy(), b.numpy(), p, r) for a, b, p, r in obs],
                    m.error,
                )
                records.append(replay(args, ledger, h[3:4], ref[j]))
        assert len(records) == 32 * (i + 1)
        print(item["version"], len(records), flush=True)
    latest, z, w = map(np.stack, zip(*records, strict=True))
    assert z.shape == (256, 3, 64, 4, 2)
    np.testing.assert_allclose(z.sum((-2, -1)), 1, rtol=0, atol=1e-10)
    return {
        "source": np.array(key),
        "latest": latest,
        "joint": z.transpose(1, 0, 2, 3, 4),
        "weight": w.transpose(1, 0, 2),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    start = perf_counter()
    doc = prepare()
    seconds = perf_counter() - start
    base.save(doc, PATH)
    if not TIMES.exists():
        with TIMES.open("x") as f:
            json.dump(
                {"run": 1704, "source": timing.sha(PATH), "seconds": seconds},
                f,
                indent=2,
            )
            f.write("\n")
    print(seconds)
