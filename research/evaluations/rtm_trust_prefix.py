"""R1210. Carry a single prefix write into later inspections and predictions."""

import numpy as np
import rtm_age_bound as internal
import rtm_trust_adapt_score as prev
import torch

plan, b, root = prev.plan, prev.b, prev.root
policy, digest = plan.policy, plan.digest
PATH = root / "rtm-autoresearch-1210-forecasts.json.gz"
CUT = 32


def tilt(h, s, cut=CUT):
    assert 1 <= cut <= h.shape[1]
    assert np.isfinite(s) and abs(s) <= 1
    if s == 0:
        return h.copy()
    # A transition after index 30 is first visible at request 32 (index 31).
    v = h.copy()
    start = h[0, : cut - 1]
    survival = np.r_[1.0, np.cumprod(1 - start)]
    mass = survival[:-1] * start * np.exp(16 * s)
    v[0, : cut - 1] = mass / (survival[-1] + mass[::-1].cumsum()[::-1])
    assert v.min() >= 0 and v.max() <= 1
    return v


def signals():
    raw = b.fresh.read(internal.direct.PATH)
    assert digest(raw) == internal.trial.FROZEN

    def extract(x):
        return np.asarray(x).reshape(192, 64)[:128, CUT - 1]

    out = {k: extract(v["s"]) for k, v in raw["outputs"].items()}
    checks = {}
    for name in internal.MODELS:
        x, meta = internal.load_model(name)
        for k in ("removed", "retracted", "currentOnly"):
            np.testing.assert_array_equal(extract(x[k]), np.zeros(128))
        np.testing.assert_array_equal(extract(x["restored"]), extract(x["residual"]))
        checks[name] = meta["sha256"]
        out[name] = extract(x["residual"])
    return out, checks


def evaluate(
    args, h, price, schedule, read, original, signals, *, cut=CUT, metric="contrast"
):
    prefix = {k: v for k, v in schedule.items() if k < cut}

    def ask(t):
        return prefix[t] if t < cut else read(t)

    def simulate(hazard):
        used, z, _ = policy.trace(
            *args, hazard, set(prefix), ask, metric, price, fixed_before=cut
        )
        assert {k: v for k, v in used.items() if k < cut} == prefix
        return used, z

    def fixed(ledger, hazard):
        first, prior, rows, error = args
        return policy.age.filter_age(first, prior, rows, ledger, error, hazard[None])[0]

    ref = np.asarray(original["joint"])
    ledger, base = simulate(h)
    np.testing.assert_allclose(base[:cut], ref[:cut], rtol=0, atol=1e-10)

    def pack(used, z):
        p = z[cut:, :, 1].sum(1)
        c, f = z[cut:, 1:3].sum(2).T
        assert np.all(c + f > 0)
        return {
            "steps": list(used),
            "replies": list(used.values()),
            "p": p.tolist(),
            "r": (c / (c + f)).tolist(),
            "state": digest(z[cut:].tolist()),
        }

    out = {"A": pack(ledger, base)}
    for name, s in signals.items():
        shifted = tilt(h, s, cut)
        chosen, d = simulate(shifted)
        b = fixed(chosen, h)
        c = fixed(ledger, shifted)
        check = ref[cut - 1].copy()
        check[1:] *= np.exp(16 * s)
        check /= check.sum()
        for t in (c, d):
            np.testing.assert_allclose(t[cut - 1], check, rtol=0, atol=1e-10)
        np.testing.assert_allclose(b[:cut], ref[:cut], rtol=0, atol=1e-10)
        if chosen == ledger:
            np.testing.assert_allclose(b, base, rtol=0, atol=1e-10)
            np.testing.assert_allclose(c, d, rtol=0, atol=1e-10)
        out[name] = {"B": pack(chosen, b), "C": pack(ledger, c), "D": pack(chosen, d)}
    return out


def run():
    original = b.fresh.read(plan.PATH)
    assert digest(original) == prev.LOCK
    prices = b.fresh.read(plan.price.PATH)
    more = b.fresh.read(plan.more.PATH)
    assert digest(prices) == plan.PRICES and digest(more) == plan.EXTRA
    entries, key = plan.more.trial.load()
    assert key == more["source"]
    rates, trained = plan.price.base.learn()
    assert trained == prices["training"]
    source = b.fresh.read(internal.direct.data.PATH)
    assert digest(source) == internal.direct.SOURCE
    ref = 2 * np.asarray(source["held"]["x"])[:128, CUT - 1, 8:].reshape(128, 4, 2)
    price = {"contrast": np.asarray(prices["prices"]["contrast"])}
    scores, checks = signals()
    paths = [None] * 128
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    for i, v in enumerate(plan.more.trial.versions):
        entry = entries[str(v)]
        block, lane = divmod(i, 8)
        side, family = divmod(lane, 4)
        with plan.more.trial.rep.active(v):
            for j, (g, args, ledger) in enumerate(
                plan.price.paths(weights, entry, family, 1)
            ):
                idx = ((block * 4 + family) * 8 + j) * 2 + side
                assert paths[idx] is None
                row = original["paths"][idx]
                oracle = row["all"]
                archive = dict(zip(oracle["steps"], oracle["replies"], strict=True))
                assert len(archive) == 32 and all(
                    archive[t] == x for t, x in ledger.items()
                )
                np.testing.assert_allclose(
                    ref[idx], row["original"]["joint"][CUT - 1], rtol=0, atol=1e-10
                )
                paths[idx] = evaluate(
                    args,
                    rates[3],
                    price,
                    ledger,
                    archive.__getitem__,
                    row["original"],
                    {k: s[idx] for k, s in scores.items()},
                )
        print(v, flush=True)
    for i in range(0, 128, 2):
        for name, s in scores.items():
            if original["firstDifference"]["original"][i // 2] >= CUT:
                assert abs(s[i] - s[i + 1]) < 1e-12
            for k in ("A", "B", "C", "D"):
                arms = []
                for j in (i, i + 1):
                    record = paths[j]["A"] if k == "A" else paths[j][name][k]
                    prefix = np.asarray(original["paths"][j]["original"]["joint"][:CUT])
                    joint = np.r_[prefix[:, :, 1].sum(1), record["p"]]
                    arms.append(record | {"joint": joint.tolist()})
                diff = plan.verify(*arms)
                if diff > CUT:
                    np.testing.assert_allclose(
                        arms[0]["r"][: diff - CUT],
                        arms[1]["r"][: diff - CUT],
                        atol=1e-12,
                        rtol=0,
                    )
    return {
        "run": 1210,
        "source": prev.LOCK,
        "models": checks,
        "direct": internal.trial.FROZEN,
        "cut": CUT,
        "signals": {k: s.tolist() for k, s in scores.items()},
        "paths": paths,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not PATH.exists()
    raw = run()
    b.fresh.write(PATH, raw)
    print(digest(raw))
