"""R1217–18. Hindsight ceilings for a single choice between frozen branches."""

import argparse
import json

import numpy as np
import rtm_trust_aligned_score as trial
import torch

b, plan, root = trial.b, trial.plan, trial.root
DIRECT = "05e891af7d119ba2c8bed2b0a6ca3bfb5ec17ee02cfc4597086e015f1e155949"


def ceiling(gains, same, offset=0.0):
    # [branch, pair, world]. Zero is always an available no-write action.
    assert gains.ndim == 3 and gains.shape[1:] == (len(same), 2)
    assert np.isfinite(gains).all() and same.dtype == bool
    free = np.maximum(0.0, gains.max(0)).mean(-1)
    together = np.maximum(0.0, gains.mean(-1).max(0))
    choice = np.where(same, together, free)
    assert np.all(free + 1e-14 >= together)
    assert choice.mean() + 1e-14 >= gains.mean((1, 2)).max()
    value = float(choice.mean())
    return {
        "off": value,
        "independent": float(free.mean()),
        "cost": float((free - choice).mean()),
        "vsBest": value - offset,
        "below": value - offset + 1e-12 < 0.0005,
    }


def influence(gain):
    pair = gain.mean(-1)
    jack = (pair.sum() - pair) / (len(pair) - 1)
    low = int(pair.argmin())
    return {
        "gain": float(pair.mean()),
        "worst": low,
        "jackRange": [float(jack.min()), float(jack.max())],
        "dropWorst": float(jack[low]),
        "byPair": pair.tolist(),
    }


def bounds(options, same, offset):
    result = {}
    for combo in ("D", "C", "B", "BCD"):
        gains = np.stack([choice[j] for choice in options for j in combo])
        result[combo] = ceiling(gains, same, offset)
    assert result["BCD"]["off"] + 1e-14 >= max(v["off"] for v in result.values())
    return result


def group(metric, cut, doc, old, y, ref, baseline):
    name = f"{metric}_{cut}"
    rows = doc["paths"][name]
    origins = [row[metric] for row in old["paths"]]
    cuts = [plan.verify(a, c) for a, c in zip(origins[::2], origins[1::2], strict=True)]
    assert cuts == old["firstDifference"][metric]
    same = np.asarray(cuts) >= cut
    p = np.array([x["joint"] for x in origins])[:, :, :, 1].sum(-1)
    base = (p - y) ** 2
    assert abs(base.mean() - ref["base"]["tool"]) < 1e-12
    offset = float(base.mean() - baseline)
    assert offset >= -1e-13
    arms = {}
    pool = []
    for key in doc["signals"]:
        option = {}
        for mode in "BCD":
            q = p.copy()
            q[:, cut:] = [row[key][mode]["p"] for row in rows]
            loss = (q - y) ** 2
            assert abs(loss.mean() - ref["arms"][key][mode]["tool"]) < 1e-12
            option[mode] = (base - loss).mean(1).reshape(64, 2)
        pool.append(option)
        selection = (option["B"] + option["D"] - option["C"]) / 2
        read = option["D"] - selection
        split = ref["arms"][key]["effects"]
        for k, v in (("selection", selection), ("interpretation", read)):
            assert abs(v.mean() - split[k]["gain"]) < 1e-12
        arms[key] = {
            "D": influence(option["D"]),
            "selection": influence(selection),
            "interpretation": influence(read),
            "bounds": bounds([option], same, offset),
        }
    return {
        "shared": int(same.sum()),
        "offset": offset,
        "arms": arms,
        "combined": bounds(pool, same, offset),
        "commonWorst": len({a["D"]["worst"] for a in arms.values()}) == 1,
    }


def report(model=None, key=None):
    source = key if model else DIRECT
    doc = trial.link(model, source)
    old = b.fresh.read(plan.PATH)
    assert trial.digest(old) == trial.earlier.prev.LOCK
    name = model or "direct"
    ref = json.loads((root / f"rtm-autoresearch-1216-{name}.json").read_bytes())
    assert ref["direct"] == DIRECT and ref["model"] == model and ref["internal"] == key
    prior = json.loads((root / "rtm-autoresearch-1209-predictive.json").read_bytes())
    assert trial.digest(b.fresh.read(trial.earlier.prior.PATH)) == prior["forecasts"]
    baseline = min(t["tool"] for t in prior["arms"].values())
    _, y, _ = plan.age.controls()["pairs"]
    values = {
        f"{m}_{c}": group(
            m, c, doc, old, y.reshape(128, 64), ref["results"][f"{m}_{c}"], baseline
        )
        for m, c in trial.trial.data.ORDER[2:]
    }
    return {
        "run": 1218 if model else 1217,
        "model": model,
        "source": source,
        "bestPolicy": baseline,
        "newTargets": 0,
        "results": values,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=trial.trial.internal.MODELS)
    p.add_argument("--internal")
    args = p.parse_args()
    assert bool(args.model) == bool(args.internal)
    b.decoder.print_report(report(args.model, args.internal))
