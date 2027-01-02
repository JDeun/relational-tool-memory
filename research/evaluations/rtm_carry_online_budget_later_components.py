"""R4991. Attribute the fixed policy's gains before and after new evidence, then refit."""

import json
from fractions import Fraction as F

import numpy as np
import rtm_carry_online_budget_later_game as later

REG = "faf8eb282ce31e32ff496d34d64a96c9f0669e52"
LOCK = "790ea95c26a238777a2a67e87c3a8149942643435289ee303cef9139d8168b0a"
bound = later.bound


def components(b, c, old, keys):
    slices = ("initial", "later")
    main = np.array([k.endswith("/all") for k in keys])
    out = {}
    check = []
    for t, name in enumerate(slices):
        labels = tuple(n for n in later.LABELS if f"/{name}/" in n)
        x, y = b[:, t::2], c[:, t::2]
        assert labels == tuple(n for i, n in enumerate(later.LABELS) if i // 8 % 2 == t)
        held = []
        for i, f in enumerate(old["folds"]):
            assert f["held"] == i and i not in f["train"]
            w = np.array(
                [float(F(f["direction"].get(k, 0)) * F(f["exactStep"])) for k in labels]
            ).reshape(2, 8)
            held.append(sum(x[i, g] @ w[g] - w[g] @ y[i, g] @ w[g] for g in range(2)))
        check.append(np.array(held))
        avg = np.mean(held, 0)
        result = later.base.scores(x, y, keys, labels)
        out[name] = {
            "fixed": avg.tolist(),
            "gain": float(avg[main].mean()),
            "fixedLosses": int((avg[~main] < 0).sum()),
            "refit": result,
        }
    delta = np.sum(check, 0) - np.array([r["gains"] for r in old["folds"]])
    error = float(abs(delta).max())
    assert error < 1e-14
    assert abs(out["initial"]["gain"] + out["later"]["gain"] - old["gain"]) < 1e-14
    return out, error


def report():
    prev = bound.ROOT / "rtm-autoresearch-4990-later-game.json"
    assert bound.sha(prev) == LOCK
    old = json.loads(prev.read_text())
    assert old["registration"] == later.REG and old["source"] == later.LOCK
    files = []
    for i, digest in enumerate(old["files"]):
        p = bound.ROOT / f"rtm-autoresearch-{4986 + i}-later.npz"
        assert bound.sha(p) == digest
        with np.load(p) as z:
            assert (
                tuple(z["groups"]) == later.GROUPS and z["keys"].tolist() == old["keys"]
            )
            assert (
                tuple(z["methods"]) == bound.METHODS and tuple(z["arms"]) == bound.ARMS
            )
            assert (
                tuple(z["modes"]) == later.base.MODES
                and str(z["registration"]) == later.REG
            )
            files.append((z["b"], z["c"]))
    B, C = (np.stack(f) for f in zip(*files, strict=True))
    data = {}
    peak = 0.0
    for a, arm in enumerate(bound.ARMS):
        data[arm] = {}
        for t, mode in enumerate(later.base.MODES):
            methods = {}
            base = old["results"][arm][mode]["methods"]
            for j, name in enumerate(bound.METHODS):
                m, err = components(
                    B[:, t, :, :, a, j], C[:, t, :, :, a, j], base[name], old["keys"]
                )
                peak = max(peak, err)
                methods[name] = m
            summary = {}
            for kind in ("initial", "later"):
                x = methods["internal"][kind]
                r = x["refit"]
                wins = np.array(r["main"]) > np.array(
                    [
                        methods[k][kind]["refit"]["main"]
                        for k in ("direct", "relationOff")
                    ]
                )
                summary[kind] = {
                    "wins": int(wins.all(0).sum()),
                    "pass": bool(r["worst"] > 0 and wins.all()),
                    "fewerLosses": r["losses"] < base["internal"]["losses"],
                    "atLeastHalf": x["gain"] >= 0.5 * base["internal"]["gain"],
                }
            data[arm][mode] = {"methods": methods, "summary": summary}
    return {
        "run": 4991,
        "registration": REG,
        "source": LOCK,
        "keys": old["keys"],
        "error": peak,
        "results": data,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    assert later.test()
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
