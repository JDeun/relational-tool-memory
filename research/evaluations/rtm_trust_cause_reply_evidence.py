"""R1699. Reassess the latest verification from subsequent observations alone."""

import json
from time import perf_counter

import numpy as np
import rtm_trust_cause_reply_fractions as fractions
import torch

last, seal, fit = fractions.last, fractions.seal, fractions.fit
panel = last.panel
LOCK = "65f05146317fcef13b3042c85c863e6cfa15849d66e82eafd288809ea295fe75"
PATH = seal.root / "rtm-autoresearch-1699-evidence.npz"
TIMES = seal.root / "rtm-autoresearch-1699-times.json"


def cumulative(full, alt, latest):
    assert full.shape == alt.shape == latest.shape
    assert np.isfinite(full).all() and np.isfinite(alt).all()
    assert (full > 0).all() and (alt > 0).all()
    result = np.zeros_like(full)
    for i, t in enumerate(latest):
        if t < 0 or i == t:
            continue
        assert 0 <= t < i and latest[i - 1] == t
        result[i] = result[i - 1] + (np.log(full[i]) - np.log(alt[i]))
    return result


def replay(args, ledger, h, ref, without, latest):
    first, prior, rows, error = args
    assert len(ledger) == 8 and len(rows) == 64

    def run(end, answers):
        ev = np.empty((1, end))
        z = panel.source.age.filter_age(
            first, prior, rows[:end], answers, error, h, evidence_out=ev
        )[0]
        return z, ev[0]

    z, full = run(64, ledger)
    np.testing.assert_allclose(z, ref, atol=1e-10, rtol=0)
    alt = full.copy()
    steps = sorted(ledger)
    assert (latest[: steps[0]] == -1).all()
    for t, end in zip(steps, steps[1:] + [64], strict=True):
        assert (latest[t:end] == t).all()
        prefix = {s: b for s, b in ledger.items() if s < t}
        masked, ev = run(end, prefix)
        np.testing.assert_allclose(masked[t:], without[t:end], atol=1e-10, rtol=0)
        np.testing.assert_array_equal(ev[:t], full[:t])
        alt[t:end] = ev[t:]
        restored, ev2 = run(end, prefix | {t: ledger[t]})
        np.testing.assert_allclose(restored, z[:end], atol=1e-10, rtol=0)
        np.testing.assert_array_equal(ev2, full[:end])
        future = {s: 1 - b for s, b in ledger.items() if s >= end}
        check, ev3 = run(64, prefix | future)
        np.testing.assert_allclose(check[:end], masked, atol=1e-10, rtol=0)
        np.testing.assert_array_equal(ev3[:end], ev)
    return full, alt, cumulative(full, alt, latest)


def extract():
    items, _, key = seal.load()
    assert seal.sha(last.PATH) == fit.data.HELD
    with np.load(last.PATH, allow_pickle=False) as f:
        assert str(f["source"]) == key
        latest, without = f["latest"], f["without"]
    h, _ = panel.source.learn()
    weights = panel.b.decoder.RevisionWeights.load(panel.b.decoder.plan.WEIGHTS)
    select = panel.source.plan.select
    records = []
    for i, item in enumerate(items):
        ref = 2 * np.asarray(item["x"])[..., 8:].reshape(32, 64, 4, 2)
        with panel.fresh.active(item["version"]):
            for j, (initial, rows, ledger) in enumerate(
                select.initial_states(weights, item, i, item["matched"], 2)
            ):
                m = select.state(initial)
                args = (
                    (m.fixed + m.waiting).numpy(),
                    m.entry.sum(0)[0].numpy(),
                    [(a.numpy(), b.numpy(), p, r) for a, b, p, r in rows],
                    m.error,
                )
                idx = len(records)
                records.append(
                    replay(args, ledger, h[3:4], ref[j], without[idx], latest[idx])
                )
        assert len(records) == (i + 1) * 32
        print(item["version"], len(records), flush=True)
    full, alt, score = map(np.stack, zip(*records, strict=True))
    return {"source": np.array(key), "full": full, "masked": alt, "score": score}


def predict(doc):
    assert seal.sha(fractions.PATH) == LOCK and seal.sha(fit.PATH) == fractions.LOCK
    with (
        np.load(fractions.PATH, allow_pickle=False) as f,
        np.load(fit.PATH, allow_pickle=False) as g,
    ):
        assert str(doc["source"]) == str(f["source"]) == str(g["source"])
        q = dict(zip(fractions.NAMES, f["tool"], strict=True))
        p = dict(
            zip(fit.ARMS, g["joint"][..., 1].sum(-1).reshape(8, 8, 32, 64), strict=True)
        )
    off = q["unchanged"]
    np.testing.assert_array_equal(off, p["no_relation"])
    out = {}
    sign = last.direction(doc["score"].reshape(off.shape))
    for name, v in (
        ("internal", p["internal"]),
        ("direct", p["direct"]),
        ("quarter", q["quarter"]),
    ):
        for suffix, k in (("against", -1), ("support", 1)):
            out[name + "_" + suffix] = np.where(sign == k, v, off)
    return {
        "fractions": np.array(LOCK),
        "names": np.array(list(out)),
        "tool": np.stack(list(out.values())),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    start = perf_counter()
    doc = extract()
    seconds = perf_counter() - start
    fractions.save(doc | predict(doc), PATH)
    if not TIMES.exists():
        with TIMES.open("x") as f:
            json.dump(
                {"run": 1699, "source": seal.sha(PATH), "seconds": seconds}, f, indent=2
            )
            f.write("\n")
    print(seconds, np.unique(last.direction(doc["score"]), return_counts=True))
