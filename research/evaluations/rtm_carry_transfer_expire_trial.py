"""R2059. Re-evaluate expiration on the previously opened signed panel."""

import json
import sys

import numpy as np
import rtm_carry_delivery_surrogate_trial as previous
import rtm_carry_transfer_expire as model
import torch

NAMES = model.NAMES
seal = previous.seal
KEY = "6d8e6d877fb0c1943f589ca02fe1be4594922c6bfef6bb00730e422a2ec971c4"
OLD = "4b797ce66f3b2b769646422e426e3feb711c3671ef6f3bdf0cbe8041395e6b34"


def evaluate(p, y, phase, matched, novel, groups, seed):
    assert p.shape == (len(NAMES), 128, 17, 64)
    draws = previous.old.draws(seed)
    full = np.ones_like(y, bool)
    protect = {
        k: matched[:, None] & (phase == j)
        for j, k in enumerate(previous.trial.PROTECT[:4], 1)
    }
    protect.update(unmatched=full & ~matched[:, None], novel=full & novel[:, None])
    loss = (p - y[:, None, :]) ** 2
    cases = {}
    for name, w in previous.scenarios().items():
        if name not in ("original", "mixture", "burst"):
            continue
        c = np.einsum("ahpt,p->aht", loss, w, optimize=True)
        gain = {
            k: previous.old.effect(c[j] - c[0], full, draws)
            for j, k in enumerate(NAMES)
            if j
        }
        assert gain["keep"] == gain["relationOff"]
        row = cases[name] = {
            "brier": dict(zip(NAMES, c.mean((1, 2)).tolist(), strict=True)),
            "gain": gain,
        }
        if name == "original":
            continue
        # Positive means retaining the nonlinear contribution helped.
        exposure = {
            k: previous.ratio(loss[2] - loss[1], mask, w, draws)
            for k, mask in groups.items()
        }
        row["retention"] = exposure
        row["protected"] = {
            k: previous.old.effect(c[-1] - c[0], mask, draws)
            for k, mask in protect.items()
        }
        assert (
            abs(
                gain["always"]["mean"]
                + exposure["new"]["mean"] * exposure["new"]["weightedCount"] / 8192
            )
            < 1e-13
        )
        assert (
            abs(
                gain["erase"]["mean"]
                - sum(
                    exposure[k]["mean"] * exposure[k]["weightedCount"]
                    for k in ("same", "first")
                )
                / 8192
            )
            < 1e-13
        )
    main = cases["mixture"]
    gates = {
        "margin": all(g["mean"] >= 0.0005 for g in main["gain"].values()),
        "paired": all(g["bounds"][0] > 0 for g in main["gain"].values()),
        "protected": all(
            g["n"] > 0 and g["mean"] >= 0 for g in main["protected"].values()
        ),
        "original": cases["original"]["gain"]["keep"]["mean"] >= -0.0005,
    }
    return {"cases": cases, "gates": gates, "pass": all(gates.values())}


def report(lock):
    assert seal.sha(model.PATH) == lock
    stored = model.panel.read(model.PATH)
    restored = model.prepare(str(stored["source"]))
    assert set(stored) == set(restored)
    for k, v in restored.items():
        np.testing.assert_array_equal(stored[k], v)
    items, key, _, added = seal.load()
    assert key == KEY
    prior = seal.SEAL.with_name("rtm-autoresearch-2048-surrogate-transfer.json")
    assert seal.sha(prior) == OLD
    ref = json.loads(prior.read_text())
    values = []
    for item in items:
        v = item["version"]
        path = seal.target(v)
        assert seal.sha(path) == ref["sources"][str(v)]["sha256"]
        values.append(previous.decode(item, previous.panel.b.fresh.read(path), key))
    y, phase = map(np.concatenate, zip(*values, strict=True))
    groups, _, _ = model.groups(model.panel.read(model.features.PATH))
    np.testing.assert_array_equal(added, groups["new"])
    matched = np.array([e["matched"] for e in items], bool).reshape(256)
    novel = np.array([e["data"]["novel"] for e in items], bool).reshape(256)
    results = {}
    for i, size in enumerate(model.basis.SIZES):
        rows = results[size] = {}
        for j, name in enumerate(("usual", "shifted")):
            s = slice(128 * j, 128 * j + 128)
            out = rows[name] = evaluate(
                stored["forecast"][i, :, s],
                y[s],
                phase[s],
                matched[s],
                novel[s],
                {k: v[s] for k, v in groups.items()},
                seal.SEEDS[j],
            )
            for case, row in out["cases"].items():
                b = ref["panels"][name]["cases"][case]["brier"]
                for k, t in (
                    ("original08", "previous"),
                    ("keep", "keep"),
                    ("simple08", "distilled"),
                ):
                    assert abs(row["brier"][k] - b[t]) < 1e-12
    main = results["large"]
    passed = all(row["pass"] for row in main.values())
    return {
        "run": 2059,
        "source": lock,
        "prior": OLD,
        "development": True,
        "newTargets": 0,
        "rows": results,
        "pass": passed,
        "predictionMet": all(
            not row["pass"] and row["cases"]["mixture"]["retention"]["new"]["mean"] < 0
            for row in main.values()
        ),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
