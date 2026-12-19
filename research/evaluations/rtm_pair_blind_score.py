"""R886–889. Evaluate the three registered questions on previously sealed forecasts."""

import numpy as np
import rtm_pair_blind_trial as trial
import torch

signed, b, inputs = trial.signed, trial.b, trial.inputs
bootstrap = trial.choice.selection.audit.bootstrap


def compare(delta, novel):
    assert delta.shape == (128, 8) and novel.shape == (128,)
    blocks = delta.reshape(4, 4, 8, 8).mean((-1, -2))
    return {
        "mean": float(delta.mean()),
        "bounds": bootstrap(blocks),
        "novel": float(delta[novel].mean()),
        "byFamily": blocks.mean(-1).tolist(),
    }


def receipts(obs, y, novel):
    losses = {k: (obs[k] - y) ** 2 for k in ("prior", "drop", "use", "checked")}
    gain = losses["prior"] - losses["checked"]
    total = compare(gain, novel)
    details = {}
    for k, mask in (("matched", obs["truth"]), ("mismatched", ~obs["truth"])):
        assert mask.sum() == 64 and (mask.reshape(4, 4, 8).sum(-1) == 4).all()
        group = gain[mask]
        blocks = group.reshape(4, 4, 4, 8).mean((-1, -2))
        details[k] = {
            "n": group.size,
            "gain": float(group.mean()),
            "bounds": bootstrap(blocks),
            "byFamily": blocks.mean(-1).tolist(),
            "brier": {label: float(v[mask].mean()) for label, v in losses.items()},
        }
    passed = all(d["gain"] >= 0.001 and d["bounds"][0] > 0 for d in details.values()) and total["novel"] >= 0
    return {
        "brier": {k: float(v.mean()) for k, v in losses.items()},
        "total": total,
        "groups": details,
        "pass": passed,
    }


def action(s, obs, y, novel):
    direct = s["direct"]
    pred = {k: np.asarray(direct[k]).reshape(128, 8) for k in ("linear", "bilinear")}
    for m, proof in s["models"].items():
        p = proof["predictions"]
        for tag, field in ((m, "anchored"), (m + "Removed", "removed"), ("base", "base")):
            pred[tag] = np.array(p[field]).reshape(128, 8)
    x = np.array([z["x"] for z in s["sets"]]).reshape(128, 8, 16)
    result = trial.choice.evaluate(x, pred, obs["truth"], y, novel, inputs.MODELS)
    assert result.pop("weights") == s["policies"]
    base = (np.array(direct["base"]).reshape(128, 8) - y) ** 2
    full = (obs["checked"] - y) ** 2
    errors = {}
    for k, w in s["policies"].items():
        weight = np.array(w)
        np.testing.assert_allclose(weight.reshape(16, 8).sum(1), 2, rtol=0, atol=1e-12)
        errors[k] = base + weight[:, None] * (full - base)
        np.testing.assert_allclose(errors[k].mean(), result["brier"][k], atol=1e-12, rtol=0)
    delta = compare(errors["uniform"] - errors["value"], novel)
    vs_none = compare(base - errors["value"], novel)
    result["directValue"] = {
        "vsUniform": delta,
        "vsNone": vs_none,
        "pass": delta["mean"] >= 0.0005
        and delta["bounds"][0] > 0
        and vs_none["mean"] >= 0.001
        and delta["novel"] >= 0,
    }
    result["internalPass"] = all(v["pass"] for v in result["models"].values())
    return result


def internal(s, y, novel):
    report = {}
    for m in inputs.MODELS:
        item = trial.periods.audit.score.model_score(s, m, y.reshape(4, 32, 8), novel.reshape(4, 32))
        p = s["models"][m]["predictions"]
        base = (np.array(p["base"]).reshape(128, 8) - y) ** 2
        adjusted = (np.array(p["anchored"]).reshape(128, 8) - y) ** 2
        blocks = (base - adjusted).reshape(4, 4, -1).mean(-1)
        item["blocks"] = blocks.tolist()
        item["bounds"] = bootstrap(blocks)
        item["pass"] = (
            min(item["gain"][k] for k in ("base", "removed", "linear", "bilinear")) >= 0.001
            and item["bounds"][0] > 0
            and item["novelVsBase"] >= 0
            and item["ordinary"]
            and max(item["maxDiff"].values()) <= 1e-6
        )
        report[m] = item
    return {"models": report, "pass": all(v["pass"] for v in report.values())}


def report():
    s, key = trial.published()
    trial.validate(s)
    hashes = {}
    labels = []
    novel = []
    ids = []
    for v in inputs.VERSIONS:
        path = trial.outcome_path(v)
        hashes[str(v)] = b.decoder.sha256_file(path)
        arc = b.fresh.read(path)
        assert arc["run"] == v and arc["seal"] == key
        entry = s["entries"][str(v)]
        with trial.blind.active(v):
            y = signed.study.run.outcomes(arc | {"sealed": entry})
        assert y.shape == (32, 64) and np.isin(y, [0, 1]).all()
        labels.append(y[:, :8])
        novel.extend(entry["data"]["novel"])
        ids.extend(p["receipt"]["attempt"] for packets in arc["outcomes"].values() for p in packets)
    assert len(ids) == len(set(ids)) == 8192 and trial.digest(sorted(ids)) == s["fresh"]
    y = np.concatenate(labels)
    novel = np.asarray(novel, bool)
    obs = trial.observations(s)
    return {
        "runs": list(inputs.VERSIONS),
        "newTargets": len(ids),
        "uniqueTargets": 37120 + len(ids),
        "primaryTargets": y.size,
        "commitment": key,
        "outcomes": hashes,
        "realReceipt": receipts(obs, y, novel),
        "simulatedSelection": action(s, obs, y, novel),
        "simulatedForecast": internal(s, y, novel),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())
