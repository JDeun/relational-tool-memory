"""R1729. Tool loss integrated over all hidden transition and correction histories."""

import json

import numpy as np
import rtm_trust_cause_hidden as hidden
import rtm_trust_cause_reply_trial as trial
import torch

seal = trial.seal


def score(n, seen, q, z, offset, y, policy):
    names = seal.run.fit.ARMS
    result = {
        k: np.zeros_like(y, float)
        for k in (
            *names,
            "updated",
            "count",
            "last",
            "fixed",
            "stationary",
            "disclosed",
        )
    }
    p = z[..., 1].sum(-1)
    for t in range(8):
        ids = np.flatnonzero(n == t)
        if not ids.size:
            continue
        h, joint, r, est = hidden.histories(t)
        mass = np.stack([(joint * (1 - r)).sum(1), (joint * r).sum(1)])
        marginal = mass.sum(1)
        np.testing.assert_allclose(marginal.sum(1), [0.87, 0.13], rtol=0, atol=1e-12)

        def evaluate(rate, prob, delta=0, ids=ids):
            b = rate.reshape(1, -1, 1)
            live = seen[ids]
            w = seal.hist.recover(q[:, None, ids], b, live)
            a = w * np.exp(delta)
            v = a / (1 - w + a)
            pred = p[:2, None, ids] + v * (p[2, ids] - p[:2, None, ids])
            return (((pred - y[ids]) ** 2) * prob.reshape(2, -1, 1)).sum((0, 1))

        for k in ("ordered", "count", "last", "fixed", "stationary"):
            result["updated" if k == "ordered" else k][ids] = evaluate(
                est[k][None, :], marginal
            )
        result["disclosed"][ids] = evaluate(est["disclosed"], mass)
        for k, s in zip(names, offset, strict=True):
            result[k][ids] = evaluate(
                est["ordered"][None, :], marginal, s[:, None, ids]
            )
        # Independent reference via frozen static-policy forecasts, sorted by count.
        k = h.sum(1)
        for name, src in (("stationary", "updated"), ("fixed", "fixed")):
            pred = policy[src][:, :, ids][:, k]
            expected = ((pred - y[ids]) ** 2 * marginal[:, :, None]).sum((0, 1))
            np.testing.assert_allclose(result[name][ids], expected, rtol=0, atol=1e-12)
    for name in ("no_episode", "no_relation"):
        np.testing.assert_allclose(result[name], result["updated"], rtol=0, atol=1e-10)
    return {k: v.reshape(8, 32, 64) for k, v in result.items()}


def report():
    items, key, counts, _, policy = seal.load()
    n, seen, q, z = seal.hist.inputs(seal.panel.PATH, seal.sha(seal.panel.PATH))
    np.testing.assert_array_equal(n, counts.ravel())
    ref = seal.root / "rtm-autoresearch-1725-trial.json"
    source = json.loads(ref.read_bytes())
    assert source["seal"] == key
    decoded = []
    for item in items:
        v = item["version"]
        raw = seal.target(v)
        assert seal.sha(raw) == source["source"][str(v)]["sha256"]
        decoded.append(trial.decode(item, trial.panel.b.fresh.read(raw), key))
    y, phase = map(np.stack, zip(*decoded, strict=True))
    with np.load(seal.run.PATH, allow_pickle=False) as f:
        data = score(
            n,
            seen,
            q,
            z,
            f["offset"],
            y.ravel(),
            {
                k: v.reshape(2, 8, -1)
                for k, v in policy.items()
                if k in ("fixed", "updated")
            },
        )
    draws = trial.grade.prev.previous.old.earlier.score.draws()
    results = {}
    for name, start in (("usual", 0), ("shifted", 4)):
        sl = slice(start, start + 4)
        valid = np.array([e["matched"] for e in items[sl]], bool)
        novel = np.array([e["data"]["novel"] for e in items[sl]], bool).reshape(
            4, 32, -1
        )[..., 0]
        subset = {k: v[sl] for k, v in data.items() if k != "disclosed"}
        stats = trial.grade.summarize(subset, phase[sl], valid, novel, draws)
        stats["disclosedBrier"] = float(data["disclosed"][sl][valid].mean())

        def against(v, sl=sl, valid=valid):
            d = (v[sl] - data["updated"][sl])[valid].reshape(4, 2, 8, 64)
            return trial.grade.score.compare(d, np.ones_like(d, bool), draws)

        stats["orderedVs"] = {
            k: against(data[k])
            for k in ("count", "last", "stationary", "disclosed", "fixed")
        }
        results[name] = stats
    return {
        "run": 1729,
        "exploratory": True,
        "seal": key,
        "source": seal.sha(ref),
        "panels": results,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
