"""R819. Matched quadratic predictors for calibrated and random subspaces."""

import json

import numpy as np
import rtm_pair_utility as utility

b, lm, ROOT, pair = utility.b, utility.lm, utility.ROOT, utility.pair


def states(proof, shape):
    anchor = np.asarray(proof["anchors"])[0]
    return {
        k: (np.asarray(proof[k]) - a).reshape(shape) for k, a in (("random", anchor[:16]), ("aligned", anchor[16:]))
    }


def training():
    sets, raw, features = utility.load()
    hidden = {}
    for name, x in features.items():
        proof = b.fresh.read(ROOT / f"rtm-autoresearch-816-{name}.json.gz")
        hidden[name] = states(proof, raw.shape)
        np.testing.assert_array_equal(hidden[name]["aligned"], x)
    y = np.stack([np.array(sets[str(v)]["labels"])[:, None, :16] for v in pair.VERSIONS])
    return sets, raw, hidden, y


def bases(raw):
    p, original, base = utility.internal.decode(raw)
    return p[..., 0], (p * original).sum(-1), (p * base).sum(-1)


def predict(train, test, y, hidden, held):
    u, _, direct = bases(train)
    d = direct - u
    residual = y - direct
    neutral, dynamic, baseline = bases(test)
    predictions = {"ignore": neutral, "dynamic": dynamic, "compatibility": baseline}
    sources = {
        "constant": (train[..., :1] * 0, test[..., :1] * 0),
        "linear": (train, test),
        "quadratic": (lm.quadratic(train), lm.quadratic(test)),
    }
    for k in ("aligned", "random"):
        x, v = hidden[k], held[k]
        if k == "aligned":
            sources["internalLinear"] = x, v
            sources["offLinear"] = x, np.zeros_like(v)
            sources["meanLinear"] = x, np.broadcast_to(lm.flatten(x).mean(0), v.shape)
        x, v = lm.quadratic(x), lm.quadratic(v)
        assert x.shape[-1] == v.shape[-1] == 152
        sources[k] = x, v
        if k == "aligned":
            sources["off"] = x, np.zeros_like(v)
            sources["mean"] = x, np.broadcast_to(lm.flatten(x).mean(0), v.shape)
    for k, (x, v) in sources.items():
        predictions[k] = neutral + (baseline - neutral) * utility.gate(x, d, residual, v)
    return predictions


def score(pred, y, novel):
    stats = {}
    for k, v in pred.items():
        loss = (v - y) ** 2
        stats[k] = {
            "early": float(loss[:, :, :8].mean()),
            "novel": float(loss[novel, :, :8].mean()),
            "wrong": float(loss[:, 3, :8].mean()),
            "sixteen": float(loss[:, :, :16].mean()),
        }
    gain = {k: v["early"] - stats["aligned"]["early"] for k, v in stats.items() if k != "aligned"}
    guards = {k: stats["compatibility"][k] - stats["aligned"][k] for k in ("novel", "wrong", "sixteen")}
    return {
        "scores": stats,
        "gain": gain,
        "guards": guards,
        "advance": min(gain.values()) >= 0.001 and min(guards.values()) >= 0,
    }


if __name__ == "__main__":
    sets, raw, features, y = training()
    ref = json.loads((ROOT / "rtm-autoresearch-818-utility.json").read_bytes())
    results = {}
    for name, f in features.items():
        reports = {}
        for i, version in enumerate(map(str, pair.VERSIONS)):
            train, test = ({k: v[j] for k, v in f.items()} for j in (1 - i, i))
            estimates = predict(raw[1 - i], raw[i], y[1 - i], train, test)
            reports[version] = score(estimates, y[i], np.array(sets[version]["novel"], bool))
            for k, s in ref["reports"][name][version]["scores"].items():
                key = {"internal": "internalLinear", "mean": "meanLinear", "off": "offLinear"}.get(k, k)
                for field, val in s.items():
                    assert abs(reports[version]["scores"][key][field] - val) < 1e-10
        results[name] = reports
    b.decoder.print_report(
        {
            "run": 819,
            "newTargets": 0,
            "reports": results,
            "advance": all(s["advance"] for m in results.values() for s in m.values()),
        }
    )
