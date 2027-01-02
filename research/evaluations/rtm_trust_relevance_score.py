"""R1274. Score inferred dependence vs always preserving or dropping old history."""

import argparse
import json

import numpy as np
import rtm_trust_relevance as study
import torch

old, b, carry, seal = study.old, study.b, study.carry, study.seal
prev = old.prev


def grade(candidate, full, reset):
    g = reset - candidate
    ref = reset - full
    return {"gain": g, "keepGain": ref, "pass": bool(ref > 0 and g >= 0.5 * ref)}


def panel(items, y, states, raw, add, prior, stats, sl, counts):
    lookup = {}
    weights = {}
    for n, row in prior["rows"].items():
        lookup[n] = {
            k: prev.loss(np.array(v)[sl], y) for k, v in row["outputs"].items()
        }
        weights[n] = np.array(row["weights"])[sl]
    for n, r in stats.items():
        if n in ("block_all", "block_reset", "random_reset"):
            continue
        lookup[n] = {}
        weights[n] = np.array(r["avg"])[sl]
        for k, z in raw.items():
            v = old.predictions(r, z, old.endpoints(add, k))
            assert carry.digest(v.tolist()) == r["hashes"][k]
            lookup[n][k] = prev.loss(v[sl], y)
    original = {
        k: (np.array([e["predictions"][k] for e in items]) - y) ** 2
        for k in items[0]["predictions"]
    }
    added = {k: (v[sl] - y) ** 2 for k, v in add.items()}
    before = {k: (v[sl] - y) ** 2 for k, v in raw.items()}
    result = prev.compare_policies(
        items, states, original, added, before, lookup, weights, counts
    )
    assert len(result["direct"]) == 89
    valid = np.array([e["matched"] for e in items], bool)
    rows = {}
    for key in ("block", "random"):
        persistent = "partial" if key == "block" else "random_all"
        for mode in ("learn", "relax"):
            n = key + "_" + mode
            rows[n] = result["rows"][n]
            for model, row in rows[n]["models"].items():
                current = lookup[n][model]
                for alt in (persistent, key + "_fixed"):
                    delta = (lookup[alt][model] - current)[valid].reshape(4, 2, 8, 64)
                    v = prev.score.compare(delta, np.ones_like(delta, bool), counts)
                    row["vs"][alt + "_" + model] = v
                    row["pass"] = row["pass"] and prev.score.better(v)
                keep = lookup[persistent][model][valid].mean()
                reset = lookup["reset"][model][valid].mean()
                summary = grade(row["brier"], float(keep), float(reset))
                if key == "random":
                    summary["pass"] = bool(
                        summary["keepGain"] < 0
                        and summary["gain"] >= 0.5 * summary["keepGain"]
                    )
                row["half"] = summary
    return result | {"rows": rows}


def report(lock):
    doc = b.fresh.read(study.PATH)
    base, data = study.inputs()
    assert carry.digest(doc) == lock and doc == study.build(base, data)
    prior, items, raw, add, _ = data
    ref = json.loads((carry.root / "rtm-autoresearch-1044-trial.json").read_bytes())
    prior_score = json.loads(
        (carry.root / "rtm-autoresearch-1271-adjacency.json").read_bytes()
    )
    assert prior_score["source"] == study.LOCK and ref["commitment"] == prev.bounds.LOCK
    outcomes = []
    for item in items:
        v = item["version"]
        path = seal.target(v)
        record = ref["outcomes"][str(v)]
        arc = b.fresh.read(path)
        assert (
            record["publication"] == arc["publication"] == prev.bounds.HEAD
            and seal.sha(path) == record["sha256"]
        )
        outcomes.append(prev.parent.trial.decode(v, item, arc, prev.bounds.LOCK))
    counts = prev.score.draws()
    panels = {}
    for name, i in (("usual", 0), ("shifted", 4)):
        sl = slice(i, i + 4)
        y, states = map(np.stack, zip(*outcomes[sl], strict=True))
        r = panel(
            items[sl],
            y,
            states,
            raw,
            add,
            prior,
            base["rows"] | doc["rows"],
            sl,
            counts,
        )
        earlier = prior_score["panels"][name]["direct"]
        assert {k: r["direct"][k] for k in earlier} == earlier
        panels[name] = r
    beliefs = {
        n: {k: float(np.mean(row[k])) for k in ("meanPrior", "meanPosterior", "final")}
        for n, row in doc["rows"].items()
    }
    decisions = {
        model: all(
            p["rows"][n + "_learn"]["models"][model]["pass"]
            for n in ("block", "random")
            for p in panels.values()
        )
        for model in seal.MODELS
    }
    half = all(
        panels["shifted"]["rows"][n + "_learn"]["models"]["olmo-1b"]["half"]["pass"]
        for n in ("block", "random")
    )
    return {
        "run": 1274,
        "eligible": False,
        "newTargets": 0,
        "source": lock,
        "primary": "olmo-1b",
        "criteria": decisions,
        "panels": panels,
        "beliefs": beliefs,
        "halfDiagnostic": half,
        "pass": all(decisions.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True)
    b.decoder.print_report(report(parser.parse_args().predictions))
