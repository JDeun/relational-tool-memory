"""R1284. Can waiting to reuse cross-history evidence suppress interference?"""

import argparse
import json

import numpy as np
import rtm_trust_defer as study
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
    assert len(result["direct"]) == 113
    valid = np.array([e["matched"] for e in items], bool)
    rows = {}
    for key in ("block", "random"):
        persistent = "partial" if key == "block" else "random_all"
        for mode in study.MODES:
            n = key + "_" + mode
            rows[n] = result["rows"][n]
            for model, row in rows[n]["models"].items():
                current = lookup[n][model]
                for alt in (persistent, key + "_fixed", key + "_learn"):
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
                        and summary["gain"] >= 0.1 * summary["keepGain"]
                    )
                row["diagnostic"] = summary
    return result | {"rows": rows}


def report(lock):
    doc = b.fresh.read(study.PATH)
    base, past, data = study.inputs()
    assert carry.digest(doc) == lock and doc == study.build(base, data)
    prior, items, raw, add, _ = data
    ref = json.loads((carry.root / "rtm-autoresearch-1044-trial.json").read_bytes())
    prior_score = json.loads(
        (carry.root / "rtm-autoresearch-1274-relevance.json").read_bytes()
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
            base["rows"] | past["rows"] | doc["rows"],
            sl,
            counts,
        )
        earlier = prior_score["panels"][name]["direct"]
        assert {k: r["direct"][k] for k in earlier} == earlier
        panels[name] = r

    decisions = {
        m: all(
            p["rows"][n + "_strict"]["models"][m]["pass"]
            for n in ("block", "random")
            for p in panels.values()
        )
        for m in seal.MODELS
    }
    diagnostics = {}
    for kind, keep in (("block", "partial"), ("random", "random_all")):
        panel_data = panels["shifted"]
        refs = panel_data["direct"]
        for mode in study.MODES:
            name = kind + "_" + mode
            summary = grade(refs[name + "_off"], refs[keep + "_off"], refs["reset_off"])
            if kind == "random":
                summary["pass"] = bool(
                    summary["keepGain"] < 0
                    and summary["gain"] >= 0.1 * summary["keepGain"]
                )
            diagnostics[name] = {
                "off": summary,
                **{
                    k: v["diagnostic"]
                    for k, v in panel_data["rows"][name]["models"].items()
                },
            }
    primary = all(
        diagnostics[n + "_strict"][k]["pass"]
        for n in ("block", "random")
        for k in ("off", "olmo-1b")
    )
    return {
        "run": 1284,
        "eligible": False,
        "newTargets": 0,
        "source": lock,
        "primary": "strict_olmo-1b",
        "criteria": decisions,
        "panels": panels,
        "diagnostics": diagnostics,
        "events": {k: v["events"] for k, v in doc["rows"].items()},
        "secondaryPass": primary,
        "pass": all(decisions.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True)
    b.decoder.print_report(report(parser.parse_args().predictions))
