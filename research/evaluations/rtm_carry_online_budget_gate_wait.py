"""R5055. Wait for an observation or a fresh read before revising."""

import json

import numpy as np
import rtm_carry_online_budget_gate_switch as switch

REG = "6d01aa9c72c0f6f384faa0b48d2f3af310e1e52b"
LOCK = "35316132089542768b60fc2f32a192f7de732cdb537846f0d31e991d2f0eaecd"
t = switch.t
TOL = switch.fit.TOL


def report():
    previous = t.path("5054-gate-switch.json")
    source = t.path("5053-gate-phase.json")
    assert t.sha(previous) == LOCK and t.sha(source) == switch.LOCK
    prior = json.loads(previous.read_text())
    raw = json.loads(source.read_text())
    ref = switch.fit.data.references()
    assert ref["keys"] == prior["keys"] == raw["keys"]
    main = np.array([k.endswith("/all") for k in ref["keys"]])
    records = {}
    results = {}
    for start, name in enumerate(("observed", "reread"), 1):
        matched = {
            "F": np.array(ref["fixed"]),
            "fixedOnly": np.array(prior["fixedOnly"]["means"]),
        }

        def mean(x, first=start):
            assert x.shape == (8, 3, 24)
            return x[:, first:].sum(1).reshape(2, 4, 24).mean(1).ravel()

        for i, action in enumerate(raw["names"]):
            matched["wait/" + action] = mean(np.array(raw["fixed"])[:, i])
        assert not matched["wait/retain"].any()
        per = {}
        for label in prior["results"]:
            controls = matched.copy()
            for mode in switch.phase.METHODS:
                v = np.array(raw["scores"][f"{label}/{mode}"])
                held = v[np.arange(8) % 4, np.arange(8)]
                controls[mode] = mean(held)
            current = controls.pop("internal")
            loss = [
                k
                for k, v in zip(ref["keys"], current, strict=True)
                if not k.endswith("/all") and v < -TOL
            ]
            wins = {
                k: int((current[main] > v[main] + TOL).sum())
                for k, v in controls.items()
            }
            ties = {
                k: int((abs(current[main] - v[main]) <= TOL).sum())
                for k, v in controls.items()
            }
            key = f"{name}/{label}"
            results[key] = {
                "losses": loss,
                "worst": float(max(0, -current[~main].min())),
                "before": prior["results"][label]["worst"],
                "gain": float(current[main].mean()),
                "wins": wins,
                "ties": ties,
                "pass": not loss and min(wins.values()) == 8,
            }
            per[label] = {
                k: v.tolist() for k, v in dict(controls, internal=current).items()
            }
        records[name] = per
    assert len(results) == 12
    return {
        "run": 5055,
        "registration": REG,
        "source": switch.LOCK,
        "prior": LOCK,
        "keys": ref["keys"],
        "scores": records,
        "results": results,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    print(json.dumps(report(), indent=2, sort_keys=True, allow_nan=False))
