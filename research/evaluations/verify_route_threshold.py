"""Check CPU inference records without training or changing either controller."""

import hashlib
import json
import lzma

import numpy as np
from verify_route import ROOT, Delivery, changes, check_model, exact, result, verify_lab


def check_reorder(report, order, model, raw, ref):
    indices = np.asarray(report["index"])
    assert np.array_equal(indices, order)
    e = Delivery(**{k: v[indices] for k, v in vars(raw).items()})
    alt = report["paths"]
    p, a, pair, _, _ = check_model(e, alt, ref[indices])
    gain = float(np.abs(p - np.asarray(model["p"])[indices]).max())
    return {
        "p_max": gain,
        "depth": changes(np.asarray(model["depth"])[indices], np.array(alt["depth"])),
        "probe": changes(np.array(model["own"]["a"])[indices], a),
        "pair": changes(np.array(model["own"]["pair"])[indices], pair),
    }


def verify(tag):
    content = (ROOT / f"{tag}.json.xz").read_bytes()
    d = json.loads(lzma.decompress(content))
    assert d["seed"] == {"c": 484501001, "d": 484601001}[tag]
    assert len(d["calibration"]) == 2048 and d["cutoff"] == np.median(d["calibration"])
    env = Delivery(**{k: np.asarray(v) for k, v in d["env"].items()})
    answers = np.asarray(d["answers"])
    verify_lab(env, answers)
    ref = exact(env, [[0.5, 0.03, 0.5], [0.5, 0.32, 0.5]])
    data = d["models"]
    main = data["fixed_cutoff"]
    scores = {}
    split = np.array(main["rank"]) > d["cutoff"]
    random = np.random.default_rng(d["seed"] + 3).permutation(512) < split.sum()
    compare = np.array(main["own"]["pair"])
    correct = (compare == answers).all(-1)
    for name, m in data.items():
        p, a, pair, _, value = check_model(env, m, ref)
        depth = np.asarray(m["depth"])
        if name in ("inside", "fixed_cutoff", "matched_random"):
            assert np.array_equal(m["rank"], main["rank"])
            if name == "inside":
                pick = np.argsort(
                    -np.array(m["rank"]).reshape(8, 64), axis=1, kind="stable"
                )[:, :32]
                held = np.zeros((8, 64), bool)
                np.put_along_axis(held, pick, True, axis=1)
                active = held.ravel()
            else:
                active = split if name == "fixed_cutoff" else random
            assert np.array_equal(depth, 1 + 2 * active)
            assert m["block"] == [512] + (
                [int(active.sum())] * 2 if active.any() else []
            )
            ideal = np.where(active[:, None], data["three"]["p"], data["one"]["p"])
            assert abs(ideal - p).max() < 1e-11
        elif name in d["direct"]:
            assert abs(exact(env, d["direct"][name]) - p).max() < 1e-11
            assert not m["block"] and not depth.any()
        else:
            n = {"one": 1, "two": 2, "three": 3}[name]
            assert m["block"] == [512] * n and (depth == n).all()
        ok = (pair == answers).all(-1)
        scores[name] = {
            "own": result(answers, pair, a, value, env.fees, np.ones(len(a), bool)),
            "drop": [
                result(answers, pair, a, value, env.fees, env.group != k)
                for k in range(4)
            ],
            "block": int(depth.sum()),
            "deep": int((depth == 3).sum()),
            "probe_diff": changes(np.array(main["own"]["a"]), a),
            "win_cutoff": int((correct & ~ok).sum()),
            "loss_cutoff": int((ok & ~correct).sum()),
        }
    ranks = np.argsort(-np.array(main["rank"]), kind="stable")
    balanced = np.column_stack(
        (ranks[:256].reshape(-1, 32), ranks[256:].reshape(-1, 32))
    ).ravel()
    audits = [
        check_reorder(o, order, main, env, ref)
        for o, order in zip(d["orders"], [balanced, ranks], strict=True)
    ]
    touched = np.arange(512) % 64 == 0
    alt = d["changed"]
    p, a, pair, _, _ = check_model(env.edit(touched), alt, ref)
    altered = abs(p - np.asarray(main["p"])).max(1) > 1e-11
    assigned = np.asarray(alt["depth"]) != main["depth"]
    decision = (pair != compare).any(1)
    probe = a != np.asarray(main["own"]["a"])
    edit = {
        name: {
            "depth": int(assigned[m].sum()),
            "prob": int(altered[m].sum()),
            "probe": int(probe[m].sum()),
            "pair": int(decision[m].sum()),
        }
        for name, m in (("other", ~touched), ("edited", touched))
    }
    assert d["restored"]
    passed = all(
        x["p_max"] < 1e-11 and x["depth"] == x["probe"] == x["pair"] == 0
        for x in audits
    ) and not any(edit["other"].values())
    dominance = all(
        x[k] > y[k]
        for n, v in scores.items()
        if n != "fixed_cutoff"
        for x, y in zip(
            [scores["fixed_cutoff"]["own"], *scores["fixed_cutoff"]["drop"]],
            [v["own"], *v["drop"]],
            strict=True,
        )
        for k in ("first", "second", "both", "net")
    )
    return {
        "sha256": hashlib.sha256(content).hexdigest(),
        "scores": scores,
        "cutoff": d["cutoff"],
        "edits": edit,
        "reorder": audits,
        "invariance": passed,
        "budget": bool(split.sum() <= 256),
        "dominates": dominance,
    }


if __name__ == "__main__":
    print(
        json.dumps(
            {k: verify(k) for k in ("c", "d")},
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
    )
