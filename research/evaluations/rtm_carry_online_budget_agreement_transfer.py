"""R5015. Fit one archived policy at a time, transfer in both directions."""

import argparse
import json
from fractions import Fraction as F
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_agreement_game as game

s = game.s
t = s.t
REG = "19a16e9581d1f432ea44260db8ceb8efe771d7c2"
LABELS = tuple(f"{part}/{k}" for part in game.BRANCHES for k in t.setup.LABELS)
TRAIN = list(range(4))
CHECKS = ("direct", "relationOff", "probability")


def evaluate(b, c, keys, labels, main):
    fit, training = t.setup.base.solve(b[:4], c[:4], keys, TRAIN, labels)
    w = np.array(
        [float(F(fit["exactStep"]) * F(fit["direction"].get(k, "0"))) for k in labels]
    ).reshape(-1, 8)
    gains = sum(b[:, g] @ v - v @ c[:, g] @ v for g, v in enumerate(w))
    assert abs(gains[:4] - training).max() < 1e-14
    assert abs(gains[:4].mean(0)[~main].min() - fit["trainMin"]) < 1e-14
    avg = gains[4:].mean(0)
    return {
        "policy": fit,
        "active": bool(w.any()),
        "panels": gains[4:].tolist(),
        "main": avg[main].tolist(),
        "gain": float(avg[main].mean()),
        "lost": [
            k
            for k, x in zip(keys, avg, strict=True)
            if not k.endswith("/all") and x < 0
        ],
    }


def report(folder):
    assert t.sha(s.old.value.TRIAL) == s.old.value.LOCK
    assert t.sha(t.path("5000-transfer-game.json")) == s.prior.bound.LOCK
    old = json.loads(t.path("5000-transfer-game.json").read_text())["results"]["both"]
    refs = [json.loads(s.old.value.TRIAL.read_text()), t.load("4920-odds-trial.json")]
    keys, data = s.prior.bound.load()
    assert all(
        x["candidates"] == list(t.ARMS) and sorted(x["means"]) == keys for x in refs
    )
    main = np.array([k.endswith("/all") for k in keys])
    assert main.sum() == 4
    matrices = []
    files = []
    for i in range(8):
        p = s.path(i, folder)
        files.append(t.sha(p))
        with np.load(p) as z:
            assert z["keys"].tolist() == keys and tuple(z["groups"]) == s.GROUPS
            assert (
                str(z["registration"]) == s.REG
                and str(z["parent"]) == data[i // 4][2]["hashes"][i % 4]
            )
            assert (
                tuple(z["arms"]) == t.ARMS
                and tuple(z["modes"]) == t.MODES
                and tuple(z["methods"]) == t.METHODS
            )
            for j, key in enumerate(("b", "c")):
                folded = z[key][:, :4] + z[key][:, 4:]
                assert abs(folded - data[i // 4][j][i % 4]).max() < 1e-14
            matrices.append((z["b"], z["c"]))
    split = [np.stack(x) for x in zip(*matrices, strict=True)]
    joined = [np.concatenate([d[j] for d in data]) for j in (0, 1)]
    results = {}
    peak = 0.0
    for i, src in enumerate(game.PANELS):
        ref = refs[1 - i]
        if ref["run"] == 4540:
            fixed = np.array([[ref["means"][k][a]["F"] for a in t.ARMS] for k in keys])[
                main
            ]
        else:
            assert ref["run"] == 4920
            fixed = np.array([ref["means"][k]["means"] for k in keys])[
                :, :, ref["methods"].index("F")
            ][main]
        assert fixed.shape == (4, 3) and np.ptp(fixed, axis=1).max() < 1e-14
        order = np.roll(np.arange(8), 4 * i)
        results[src] = {}
        for a, arm in enumerate(t.ARMS):
            results[src][arm] = {}
            for r, mode in enumerate(t.MODES):
                record = {}
                for name, arr, labels in (
                    ("joined", joined, t.setup.LABELS),
                    ("split", split, LABELS),
                ):
                    metrics = {}
                    for m, method in enumerate(t.METHODS):
                        b, c = [x[order, r, :, :, a, m] for x in arr]
                        out = evaluate(b, c, keys, labels, main)
                        if i == 0 and name == "joined":
                            baseline = old[arm][mode]["methods"][method]
                            peak = max(
                                peak,
                                float(
                                    abs(
                                        np.array(out["panels"]) - baseline["panels"]
                                    ).max()
                                ),
                            )
                            assert out["lost"] == baseline["lost"]
                        metrics[method] = out
                    internal = metrics["internal"]
                    delta = np.array(internal["main"]) - np.vstack(
                        [fixed[:, a]] + [metrics[k]["main"] for k in CHECKS]
                    )
                    wins = int((delta > 0).all(0).sum())
                    record[name] = {
                        "methods": metrics,
                        "fixed": fixed[:, a].tolist(),
                        "wins": wins,
                        "pass": internal["active"]
                        and wins == 4
                        and not internal["lost"],
                    }
                results[src][arm][mode] = record
    assert peak < 1e-14
    return {
        "run": 5015,
        "registration": REG,
        "trainingArchives": results,
        "replayError": peak,
        "keys": keys,
        "files": files,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--folder", type=Path, default=t.ROOT)
    if not __debug__:
        parser.error("Assertions required")
    print(
        json.dumps(
            report(parser.parse_args().folder),
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
    )
