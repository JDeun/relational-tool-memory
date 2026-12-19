"""R5000. Apply the three frozen R4540 policies without learning from R4920."""

import argparse
import hashlib
import json
from fractions import Fraction as F
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_later_game as setup

REG = "7f59b0bf72e18a12b777229f7cf8bdb473acdf62"
LOCKS = {
    "4990-later-game.json": "790ea95c26a238777a2a67e87c3a8149942643435289ee303cef9139d8168b0a",
    "4991-later-components.json": "b3e1eee40902d4aa26fb5f69f94b9415ddd8b55a147151eb1ba17372ac69497f",
    "4920-odds-trial.json": "1eca4136f3aae43c31622c4803c399e9de9b9f89552e3538b7296059fc57cc68",
}
ROOT = setup.bound.ROOT
ARMS = setup.bound.ARMS
METHODS = setup.bound.METHODS
MODES = setup.base.MODES
STAGES = ("both", "initial", "later")


def path(name, folder=ROOT):
    return folder / f"rtm-autoresearch-{name}"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load(name):
    p = path(name)
    assert sha(p) == LOCKS[name]
    return json.loads(p.read_text())


def policy(info, stage):
    assert info["train"] == [0, 1, 2, 3]
    labels = setup.LABELS
    allowed = set(
        labels if stage == "both" else (k for k in labels if f"/{stage}/" in k)
    )
    assert info["direction"].keys() <= allowed
    v = [F(info["direction"].get(k, 0)) for k in labels]
    t = F(info["exactStep"])
    assert sum(v) == 1 and min(v) >= 0 and 0 <= t <= 1 and float(t) == info["step"]
    assert (t > 0) == (info["status"] == "feasible")
    out = np.array([float(t * x) for x in v]).reshape(4, 8)
    assert out.reshape(4, 4, 2).sum(-1).max() <= 1 + 1e-14
    if stage == "initial":
        assert not out[1::2].any()
    if stage == "later":
        assert not out[::2].any()
    return out


def freeze():
    both = load("4990-later-game.json")
    split = load("4991-later-components.json")
    assert (
        split["source"] == LOCKS["4990-later-game.json"]
        and both["keys"] == split["keys"]
    )
    out = {}
    for stage in STAGES:
        for a in ARMS:
            for mode in MODES:
                for m in METHODS:
                    if stage == "both":
                        info = both["results"][a][mode]["methods"][m]["pooled"]
                    else:
                        info = split["results"][a][mode]["methods"][m][stage]["refit"][
                            "pooled"
                        ]
                    out[stage, a, mode, m] = policy(info, stage), info["trainMin"]
    assert len(out) == 144
    stamp = hashlib.sha256(
        np.stack([v[0] for v in out.values()]).astype("<f8").tobytes()
    ).hexdigest()
    return both, out, stamp


def read_panels(folder, train, held, keys):
    pairs = []
    stamps = []
    peak = prefix = 0.0
    for j in range(4):
        if held:
            p = path(f"{4996 + j}-transfer-matrix.npz", folder)
            ref = sha(path(f"{4992 + j}-transfer-duration.npz"))
        else:
            p = path(f"{4986 + j}-later.npz")
            assert sha(p) == train["files"][j]
        with np.load(p) as z:
            assert z["keys"].tolist() == keys and tuple(z["groups"]) == setup.GROUPS
            assert (
                tuple(z["arms"]) == ARMS
                and tuple(z["methods"]) == METHODS
                and tuple(z["modes"]) == MODES
            )
            if held:
                assert str(z["registration"]) == REG and int(z["run"]) == 4996 + j
                assert (
                    str(z["source"]) == LOCKS["4920-odds-trial.json"]
                    and str(z["duration"]) == ref
                )
                peak = max(peak, float(z["full"]))
            peak = max(peak, float(z["error"]))
            prefix = max(prefix, float(z["prefix"]))
            pairs.append((z["b"], z["c"]))
            stamps.append(sha(p))
    assert prefix < 1e-8 and peak < 1e-14
    b, c = (np.stack(x) for x in zip(*pairs, strict=True))
    assert b.shape == (4, 2, 4, 24, 3, 8, 8) and c.shape == (*b.shape, 8)
    assert np.isfinite(b).all() and np.isfinite(c).all()
    return b, c, {"hashes": stamps, "prefix": prefix, "error": peak}


def apply(b, c, w):
    values = np.einsum("ngki,gi->nk", b, w) - np.einsum("gi,ngkij,gj->nk", w, c, w)
    other = np.array(
        [
            sum(b[n, g] @ w[g] - w[g] @ c[n, g] @ w[g] for g in range(4))
            for n in range(4)
        ]
    )
    assert abs(other - values).max() < 1e-14
    return values


def report(folder):
    # Recover all fitted weights and validate their original training losses first.
    prev, policies, stamp = freeze()
    keys = prev["keys"]
    main = np.array([k.endswith("/all") for k in keys])
    assert main.sum() == 4 and len(main) == 24
    train_b, train_c, _ = read_panels(ROOT, prev, False, keys)
    err = 0.0
    for (_, arm, mode, m), (w, expected) in policies.items():
        idx = (
            slice(None),
            MODES.index(mode),
            slice(None),
            slice(None),
            ARMS.index(arm),
            METHODS.index(m),
        )
        got = apply(train_b[idx], train_c[idx], w)
        err = max(err, float(abs(got.mean(0)[~main].min() - expected)))
    assert err < 1e-14
    ref = load("4920-odds-trial.json")
    assert sorted(ref["means"]) == keys and ref["candidates"] == list(ARMS)
    labels = [ref["methods"].index(n) for n in ("internal", "F")]
    comparison = np.array([ref["means"][k]["means"] for k in keys])[:, :, labels]
    b, c, checks = read_panels(folder, prev, True, keys)
    data = {}
    for stage in STAGES:
        data[stage] = {}
        for a, arm in enumerate(ARMS):
            data[stage][arm] = {}
            for i, mode in enumerate(MODES):
                values = {}
                for j, name in enumerate(METHODS):
                    w, _ = policies[stage, arm, mode, name]
                    rows = apply(b[:, i, :, :, a, j], c[:, i, :, :, a, j], w)
                    avg = rows.mean(0)
                    values[name] = {
                        "panels": rows.tolist(),
                        "means": avg.tolist(),
                        "main": avg[main].tolist(),
                        "gain": float(avg[main].mean()),
                        "worst": float(avg[~main].min()),
                        "lost": [
                            k
                            for k, x in zip(keys, avg, strict=True)
                            if not k.endswith("/all") and x < 0
                        ],
                        "active": bool(w.any()),
                    }
                internal = values["internal"]
                direct = np.array(
                    [values[n]["main"] for n in ("direct", "relationOff")]
                )
                stronger = np.array(
                    [values[n]["main"] for n in ("linearized", "probability")]
                )
                base = comparison[:, a, :][main].T
                weak = (np.array(internal["main"]) > direct).all(0)
                strong = weak & (
                    np.array(internal["main"]) > np.vstack([stronger, base[1]])
                ).all(0)
                data[stage][arm][mode] = {
                    "methods": values,
                    "original": base[0].tolist(),
                    "fixed": base[1].tolist(),
                    "wins": int(weak.sum()),
                    "strongWins": int(strong.sum()),
                    "pass": bool(weak.all() and internal["worst"] > 0),
                    "strongPass": bool(strong.all() and internal["worst"] > 0),
                }
    return {
        "run": 5000,
        "registration": REG,
        "locks": LOCKS,
        "policies": stamp,
        "trainError": err,
        "held": checks,
        "keys": keys,
        "results": data,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--folder", type=Path, default=ROOT)
    p.add_argument("--freeze", action="store_true")
    if not __debug__:
        p.error("Assertions required")
    args = p.parse_args()
    print(
        json.dumps(
            freeze()[2] if args.freeze else report(args.folder),
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
    )
