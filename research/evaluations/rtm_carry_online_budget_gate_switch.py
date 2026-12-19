"""R5054. Pick a fixed or learned revision per observed phase on training folds only."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_gate_phase as phase

fit = phase.fit
t = phase.t
REG = phase.REG
LOCK = "0c5c6bda2fe006e3785a674d3b5945bcebbf51edd4b037022132984a5da76348"


def choose(train, main):
    assert train.shape in ((4, 3, 48), (5, 3, 48))
    plans = np.array(list(product(range(len(train)), repeat=3)))
    estimates = train[plans, np.arange(3)].sum(1)
    tau = 2e-5
    scores = 0.75 * estimates[:, main].mean(1) - 0.25 * tau * (
        np.logaddexp.reduce(-estimates[:, ~main] / tau, axis=1) - np.log(40)
    )
    i = int(np.flatnonzero(scores >= scores.max() - fit.TOL)[0])
    assert np.isfinite(scores).all()
    return plans[i].tolist(), float(scores[i])


def select(data, main, preset=None):
    held = np.zeros((8, 24))
    records = []
    for h in range(4):
        train = [i for i in range(8) if i % 4 != h]
        test = [h, 4 + h]
        d = data[h]
        if preset is None:
            obs = (
                d[train]
                .reshape(2, 3, -1, 3, 24)
                .mean(1)
                .transpose(1, 2, 0, 3)
                .reshape(-1, 3, 48)
            )
            plan, utility = choose(obs, main)
        else:
            plan = preset[h]["plan"]
            utility = None
        held[test] = d[test][:, plan, np.arange(3)].sum(1)
        records.append({"held": test, "train": train, "plan": plan, "utility": utility})
    means = held.reshape(2, 4, 24).mean(1).ravel()
    return records, held, means


def report(worst):
    src = t.path("5053-gate-phase.json")
    assert t.sha(src) == LOCK
    raw = json.loads(src.read_text())
    assert tuple(raw["sources"]) == phase.LOCKS and tuple(raw["names"]) == phase.NAMES
    keys = raw["keys"]
    main = np.array([k.endswith("/all") for k in keys])
    assert main.sum() == 8
    fixed = np.broadcast_to(np.array(raw["fixed"]), (4, 8, 4, 3, 24))
    baseplans, basepanels, control = select(fixed, main)
    refs = np.array(fit.data.references()["fixed"])
    reports = {}
    scores = {}
    for doc in phase.load(worst):
        for arm in t.ARMS:
            prefix = f"{doc['run']}/{arm}"
            info = {}
            controls = {"fixedOnly": control, "F": refs}
            for mode in phase.METHODS:
                v = np.array(raw["scores"][prefix + "/" + mode])
                d = np.concatenate([fixed, v[:, :, None]], axis=2)
                preset = info["internal"]["plans"] if mode in fit.SWAPS else None
                plans, panels, means = select(d, main, preset)
                if mode == "internal":
                    cur = means
                    skipped = sum(4 not in p["plan"] for p in plans)
                    for h, plan in enumerate(plans):
                        if 4 not in plan["plan"]:
                            assert plan["plan"] == baseplans[h]["plan"]
                            np.testing.assert_array_equal(
                                panels[[h, h + 4]], basepanels[[h, h + 4]]
                            )
                else:
                    controls[mode] = means
                info[mode] = {
                    "plans": plans,
                    "panels": panels.tolist(),
                    "means": means.tolist(),
                }
            wins = {
                k: int((cur[main] > v[main] + fit.TOL).sum())
                for k, v in controls.items()
            }
            ties = {
                k: int((abs(cur[main] - v[main]) <= fit.TOL).sum())
                for k, v in controls.items()
            }
            losses = [
                k
                for k, v in zip(keys, cur, strict=True)
                if not k.endswith("/all") and v < -fit.TOL
            ]
            reports[prefix] = {
                "skipped": skipped,
                "wins": wins,
                "ties": ties,
                "losses": losses,
                "priorLossCount": len(doc["results"][arm]["losses"]),
                "gain": float(cur[main].mean()),
                "worst": float(max(0, -cur[~main].min())),
                "pass": min(wins.values()) == 8 and not losses,
            }
            scores[prefix] = info
    return {
        "run": 5054,
        "registration": REG,
        "source": LOCK,
        "keys": keys,
        "choices": (*phase.NAMES, "learned"),
        "fixedOnly": {
            "plans": baseplans,
            "panels": basepanels.tolist(),
            "means": control.tolist(),
        },
        "scores": scores,
        "results": reports,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--worst", type=Path, default=t.path("5052-gate-worst.json"))
    print(
        json.dumps(
            report(p.parse_args().worst), indent=2, sort_keys=True, allow_nan=False
        )
    )
