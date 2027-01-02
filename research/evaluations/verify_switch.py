"""Recompute native receipt scores and check interchanges without loading Torch."""

import hashlib
import json
import lzma
from pathlib import Path

import numpy as np
from switch_corpus import manifests
from switch_direct import fit, predict
from switch_wire import verify

DIR = Path("research/results/rtm-switch-496")


def logged(raw):
    n = len(raw["q"])
    previous = np.array(raw["previous"])
    q = np.array(raw["q"])
    assert np.all((q[:, 0] >= 0) & (q[:, 0] < 4) & (q[:, 1] >= 4) & (q[:, 1] < 8))
    k = 8 * (2 ** (q % 4))
    x = np.zeros((n, 4, 2, 3))
    gain = np.zeros((n, 4, 2), int)
    gross = np.zeros_like(gain)
    for i, pair in enumerate(raw["measurements"]):
        for s in range(4):
            for axis, ms in enumerate(pair):
                current = ms[int(bool(s & (2 - axis)))]
                x[i, s, axis] = [ms[previous[i, axis]][0], current[1], current[2]]
                gross[i, s, axis] = current[3]
                gain[i, s, axis] = current[3] * k[i, axis] - 1024
    return x, gain, gross, k


def memory(model, x):
    weights = {key: np.asarray(v) for key, v in model["state"]["parameters"].items()}
    feats = np.arcsinh(x / [8, 3, 16]).reshape(-1, 4, 6)
    hidden = np.tanh(feats @ weights["0.weight"].T + weights["0.bias"])
    return hidden @ weights["2.weight"].T + weights["2.bias"]


def alignment(model, train, x):
    z = memory(model, train)
    contrast = np.stack(
        [(z[:, 2:] - z[:, :2]).mean((0, 1)), (z[:, 1::2] - z[:, ::2]).mean((0, 1))]
    )
    u = contrast / np.linalg.norm(contrast, axis=1, keepdims=True)
    assert np.max(np.abs(u - model["axes"])) < 5e-5
    assert np.max(np.abs(memory(model, x) - model["memory"])) < 5e-5
    assert np.max(np.abs(u @ np.array(model["random_axes"]).T)) < 5e-5
    return float(u[0] @ u[1])


def readouts(bundle):
    return {
        **{
            m: np.array(bundle["inside"][m]) > 0
            for m in ("base", "negated", "no_old", "no_probe", "natural", "hook")
        },
        "late": np.array(bundle["late"]["natural"]) > 0,
        **{k: np.array(p) > 0.5 for k, p in bundle["direct"].items()},
    }


def scores(a, t, gain, old, k):
    def record(mask):
        ok = (a == t)[mask]
        sample = gain[mask]
        return {
            "rows": len(ok),
            "first": int(ok[:, 0].sum()),
            "second": int(ok[:, 1].sum()),
            "both": int(ok.all(1).sum()),
            "beneficial": int((sample > 0).sum()),
            "predicted": int(a[mask].sum()),
            "net_bytes": int((sample * a[mask]).sum()),
            "best_bytes": int(np.maximum(sample, 0).sum()),
        }

    old_id = 2 * old[:, 0] + old[:, 1]
    state = np.broadcast_to(np.arange(4), a.shape[:2])
    changed = state ^ old_id[:, None]
    out = {
        "all": record(state >= 0),
        "stable": record(changed == 0),
        "both_changed": record(changed == 3),
        "one_changed": record((changed == 1) | (changed == 2)),
    }
    for j in range(4):
        out[f"without{j}"] = record(state != j)
    for copies in [8, 16, 32, 64]:
        mask = np.broadcast_to(k[:, None, :], t.shape) == copies
        out[f"k{copies}"] = {
            "correct": int(((a == t) & mask).sum()),
            "n": int(mask.sum()),
            "positive": int((t & mask).sum()),
        }
    return out


def agreement(src, dst):
    a, b = map(np.array, (src, dst))
    return {
        "max_error": float(np.max(np.abs(a - b))),
        "flips": int(((a > 0) != (b > 0)).sum()),
        "n": a.size,
    }


def bincount(mask, original, patched, original_truth, target, natural):
    # Dimension 1 is the selected policy. Dimension 2 is the answer.
    before = (original == original_truth).all(-1)
    after = (patched == target).all(-1)
    same = np.array([[False, True], [True, False]])
    collateral = ((patched != original) & same).any(-1)
    hit = ((patched == target) & ~same).any(-1)

    def count(pred):
        return int((pred & mask).sum())

    return {
        "n": int(mask.sum()),
        "worlds": int(mask.any(1).sum()),
        "original": count(before),
        "after": count(after),
        "strict": count(before & after),
        "changed_other": count(collateral),
        "hit_target": count(hit),
        "match_natural": count((patched == natural).all(-1)),
        "eligible": count(before & (natural == target).all(-1)),
        "eligible_strict": count(before & after & (natural == target).all(-1)),
    }


def causal(bundle, answers, t, x, k, table):
    i = np.arange(len(t))
    base = i % 4
    alt = base[:, None] ^ np.array([2, 1])
    donor = (i + 1) % len(t)
    goal = t[i[:, None], alt]
    original_truth = np.repeat(t[i, base, None, :], 2, 1)
    changed = (goal != original_truth).any(-1)
    conflict = ((goal != t[donor, 3 - base, None, :]) & np.eye(2, dtype=bool)).any(-1)
    full = np.ones_like(changed, bool)
    labels = {
        "flip": changed,
        "stable": ~changed,
        "all": full,
        "flip_conflict": changed & conflict,
        "conflict": conflict,
    }
    output = {}
    for path, m in (("inside", "hook"), ("late", "late"), ("direct", "full")):
        ordinary = answers[m]
        before = np.repeat(ordinary[i, base, None, :], 2, axis=1)
        natural = ordinary[i[:, None], alt]
        actions = {
            "keep": before,
            "invert": before ^ np.eye(2, dtype=bool),
            "donor_answer": np.repeat(ordinary[donor, 3 - base, None, :], 2, 1),
            "natural": natural,
        }
        if path != "direct":
            ex = bundle[path]["exchange"]
            for key, values in ex.items():
                v = np.array(values) > 0
                actions[key] = np.repeat(v[:, None], 2, axis=1) if v.ndim == 2 else v
        else:
            # Use the donor's measured relation at the recipient's horizon.
            src = x[donor, 3 - base]
            v = predict(src.reshape(-1, 3), k.reshape(-1), table).reshape(-1, 2) > 0.5
            actions["swap"] = np.where(np.eye(2, dtype=bool), v[:, None, :], before)
        result = {}
        for name, patch in actions.items():
            result[name] = {
                g: bincount(mask, before, patch, original_truth, goal, natural)
                for g, mask in labels.items()
            }
            if name in ("both", "copy"):
                both_goal = t[i, 3 - base]
                result[name]["two_strict"] = int(
                    (
                        (before[:, 0] == original_truth[:, 0]).all(1)
                        & (patch[:, 0] == both_goal).all(1)
                    ).sum()
                )
            if name in ("placebo", "erase"):
                result[name]["both_original"] = int(
                    (patch == original_truth).all(-1).sum()
                )
                result[name]["intact"] = int((patch == before).all(-1).sum())
        output[path] = result
    return output


def score(raw):
    train, held, results = raw["train"], raw["held"], raw["results"]
    assert not {x[0] for x in train["ids"]} & {x[0] for x in held["ids"]}
    audit = {"train": verify(train), "held": verify(held)}
    xt, _, yt, _ = logged(train)
    x, gain, _, k = logged(held)
    t = gain > 0
    old = np.array(held["previous"])
    answers = readouts(results)
    training = fit(xt[:, [0, 3]].reshape(-1, 3), yt[:, [0, 3]].ravel())
    for m, p in results["direct"].items():
        obs = predict(
            x.reshape(-1, 3), np.repeat(k[:, None, :], 4, 1).ravel(), training, m
        )
        assert np.array_equal(obs.reshape(t.shape), p)
    directions = {m: alignment(results[m], xt, x) for m in ("inside", "late")}
    natural = {m: scores(a, t, gain, old, k) for m, a in answers.items()}
    exchange = causal(results, answers, t, x, k, training)
    b = results["inside"]
    i = np.arange(len(x))
    base = i % 4
    arch = b["audit"]
    wrong = np.array(arch["wrong"]) > 0
    right = np.array(arch["correct"]) > 0
    fact = t[i, base]
    assert np.array_equal(
        np.array(arch["altered"]), x[i, base, 0, 2] != x[i, base ^ 2, 0, 2]
    )
    patch = b["exchange"]
    repair = {
        "wrong": int((wrong == fact).all(1).sum()),
        "right": int((right == fact).all(1).sum()),
        "changed": int((wrong != right).any(1).sum()),
        "collateral": int((wrong[:, 1] != right[:, 1]).sum()),
        "altered": sum(arch["altered"]),
        "original": agreement(arch["correct"], np.array(b["natural"])[i, base]),
    }
    native = {
        "natural": agreement(b["natural"], b["hook"]),
        "swap": agreement(patch["swap"], patch["hook"]),
    }

    def strict(name, group):
        return exchange["inside"][name][group]["strict"]

    gates = {
        "exceeds_direct": all(
            natural["hook"][g][key] > natural[d][g][key]
            for g in ("all", "without0", "without1", "without2", "without3")
            for d in ("full", "recent", "history", "late")
            for key in ("first", "second", "both")
        ),
        "native": all(
            m["flips"] == 0 and m["max_error"] < 0.001 for m in native.values()
        ),
        "selective": (
            all(
                strict("hook", "flip") > strict(name, "flip")
                for name in ("copy", "other", "matched")
            )
            and strict("hook", "stable") >= strict("copy", "stable")
            and exchange["inside"]["hook"]["stable"]["n"] > 0
        ),
        "beats_donor": strict("hook", "conflict") > strict("donor_answer", "conflict"),
    }
    return {
        "wire": audit,
        "directions": directions,
        "natural": natural,
        "causal": exchange,
        "repair": repair,
        "native": native,
        "gates": gates,
    }


def main():
    out = {}
    previous = None
    for tag in ("06", "17"):
        raw = (DIR / f"q{tag}.json.xz").read_bytes()
        data = json.loads(lzma.decompress(raw))
        assert data["reader"]["tag"] == tag and data["corpus"] == manifests()
        if previous:
            for part in ("a", "b"):
                for key in ("train", "held"):
                    assert previous[part][key] == data[part][key]
        previous = data
        out[tag] = {
            "sha256": hashlib.sha256(raw).hexdigest(),
            "zlib": data["zlib"],
            "model": data["reader"]["sha256"],
            "lengths": data["reader"]["lengths"],
            **{letter: score(data[letter]) for letter in ("a", "b")},
        }
    print(json.dumps(out, sort_keys=True, allow_nan=False, indent=1))


if __name__ == "__main__":
    main()
