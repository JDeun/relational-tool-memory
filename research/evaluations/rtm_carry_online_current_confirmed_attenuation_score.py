"""R2910–2912. Secondary test on the same signed histories, separate family."""

import json

import numpy as np
import rtm_carry_online_current_confirmed_attenuation as frozen
import rtm_carry_online_current_confirmed_trial as trial
import torch

previous, seal, panel, decode = trial.previous, trial.seal, trial.panel, trial.decode
W, TARGETS, effect = trial.W, trial.TARGETS, trial.effect
NAMES = (*frozen.NAMES, "0.8B", "full", "none")


def controls(name):
    return (name + "-direct", name + "-off", "0.8B", "full", "none")


def evaluate(doc, s, y, phase, matched, novel, seed):
    assert y.shape == phase.shape == (128, 64)
    assert seal.DRAWS == previous.seal.DRAWS
    sample = previous.draws(seed)
    masks = {
        "all": np.ones_like(phase, bool),
        "matchedReturn": (phase == 3) & matched[:, None],
        "change": phase == 1,
        "fault": phase == 2,
        "returnedFault": phase == 4,
        "novel": np.broadcast_to(novel[:, None], phase.shape),
    }
    results, primary = {}, []
    for t, schedule in enumerate(frozen.SCHEDULES):
        p = doc["forecast"][t, :, s]
        risk = dict(
            zip(
                NAMES,
                np.einsum("ahpt,p->aht", (p - y[:, None, :]) ** 2, W),
                strict=True,
            )
        )
        rows = {}
        for name in frozen.CANDIDATES:
            gains = {}
            for other in controls(name):
                gains[other] = {}
                for key in TARGETS:
                    r, v = effect(risk[other] - risk[name], masks[key], sample)
                    gains[other][key] = r
                    primary.append((f"{schedule}/{name}/{other}/{key}", r["mean"], v))
            protection = {
                k: effect(risk["none"] - risk[name], masks[k], sample)[0]
                for k in seal.PROTECT
            }
            rows[name] = {"gains": gains, "protect": protection}
        results[schedule] = {
            "candidates": rows,
            "brier": {k: float(v.mean()) for k, v in risk.items()},
        }
    return results, primary


def decide(tests, rows):
    assert len(tests) == 80 and frozen.SCHEDULES == previous.frozen.SCHEDULES
    main = previous.family(tests, {name: controls(name) for name in frozen.CANDIDATES})
    result = {}
    for name in frozen.CANDIDATES:
        bound = [
            r["lower"]
            for label, r in main["contrasts"].items()
            if label.split("/")[2] == name
        ]
        protect = [
            s["candidates"][name]["protect"][k]["mean"]
            for env in rows.values()
            for s in env.values()
            for k in seal.PROTECT
        ]
        assert len(bound) == 40 and len(protect) == 20
        missing = main["critical"] is None or None in protect
        safe = None if None in protect else min(protect) >= 0
        result[name] = {
            "protected": safe,
            "secondaryPass": None if missing else min(bound) > 0 and safe,
        }
    return result, main


def report(items, key, doc):
    aux = frozen.verify(doc)
    idx = [trial.NAMES.index(k) for k in ("0.8B", "full", "none")]
    doc = {
        "forecast": np.concatenate((aux["forecast"], doc["forecast"][:, idx]), axis=1)
    }
    sources, ys, phases = {}, [], []
    for item in items:
        v = item["version"]
        path = seal.target(v)
        arc = panel.b.fresh.read(path)
        y, phase = decode(item, arc, key)
        ys.append(y)
        phases.append(phase)
        sources[str(v)] = {"sha256": seal.sha(path), "publication": arc["publication"]}
    assert len({s["publication"] for s in sources.values()}) == 1
    y, phase = np.concatenate(ys), np.concatenate(phases)
    matched = np.array([e["matched"] for e in items], bool).reshape(256)
    novel = np.array([e["data"]["novel"] for e in items], bool).reshape(256)
    assert y.shape == (256, 64) and np.isin(y, (0, 1)).all()
    rows = {}
    tests = []
    for j, k in enumerate(("usual", "shifted")):
        s = slice(128 * j, 128 * (j + 1))
        rows[k], effects = evaluate(
            doc, s, y[s], phase[s], matched[s], novel[s], seal.SEEDS[j]
        )
        tests.extend(effects)
    decision, primary = decide(tests, rows)
    return {
        "run": 2912,
        "rates": aux["rates"].tolist(),
        "seal": key,
        "sources": sources,
        "requests": 16384,
        "rows": rows,
        "decision": decision,
        "primary": primary,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(*seal.load()), sort_keys=True, indent=2, allow_nan=False))
