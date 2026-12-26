"""R5731/32. Locked public CI replay, with separate feature-only model inputs."""

import argparse
import json
from io import BytesIO
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_confirmation_source_ci_fit as fit
import rtm_carry_online_budget_confirmation_source_ci_live as live
import rtm_carry_online_budget_confirmation_source_ci_loss as loss

train = fit.train
source, check = train.source, train.check
REG = fit.REG
FITTED = "7823b068d9cd870819593fa7e8c31b10a309aac6688c47b7624d44717d6858cd"
TRAINED = (
    "82b7839390eb4bb29c7ce7a4ecd20ceb303f21c322516daa4c5c55908194414b",
    "f7ed699e1177187725c3d0c8f2dc415bd3ab85ffe12ca54f3ef645dd1e2df41b",
)
BONES = ("qwen", "gemma")
ARMS = (*live.ARMS, *fit.direct.ARMS)
KEYS = (
    "run",
    "registration",
    "training",
    "fitted",
    "trained",
    "metadata",
    "inputs",
    "predictions",
    "seeds",
    "arms",
    "names",
    "fields",
    "selected",
    "fee",
    "margin",
    "bootstrapSeed",
    "draws",
)
WINDOW = {5731: "validation", 5732: "test"}
MARGIN = 0.001
ROOT = check.ROOT
VALIDATION = "fac148774ae18ee185e61ec7c6cef676aeb896218bf64f52053968f2d9ad1787"


def path(n, label):
    return ROOT / f"rtm-autoresearch-{n}-confirmation-source-ci_{label}.json"


def verify_pair(p):
    meta = json.loads(p.read_text())
    if meta["raw"] != check.sha(p.with_suffix(".npz")):
        raise ValueError("Broken raw reference")
    return meta


def pack(x):
    buf = BytesIO()
    np.save(buf, np.ascontiguousarray(x), allow_pickle=False)
    return buf.getvalue()


def locked_validation():
    p = path(5731, "validation")
    if not VALIDATION or check.sha(p) != VALIDATION:
        raise ValueError("Unpinned validation")
    meta = verify_pair(p)
    with np.load(p.with_suffix(".npz")) as v:
        if (
            meta["selected"] != v["selected"].item()
            or meta["selected"] != select(v["means"])
        ):
            raise ValueError("Validation selection mismatch")
        np.testing.assert_array_equal(v["means"], meta["means"])
    return meta


def cohort(n):
    source.prev.verify(train.DEST, fit.LOCK)
    source.prev.verify(fit.DEST, FITTED)
    originally = train.read("train", train.RUNS, train.DIGEST)
    if n == 5732:
        validation = locked_validation()
        originally += train.read(
            "validation", path(5731, "validation_runs"), validation["metadata"]
        )
    name = WINDOW[n]
    runs = path(n, name + "_runs")
    digest = check.sha(runs)
    rows = train.read(name, runs, digest)
    with np.load(train.RAW) as tr:
        v, stats = train.materialize(name, rows, originally, tr)
    return v, stats, digest


def emit(n, dest):
    v, _, _ = cohort(n)
    data = pack(v["x"])
    if not dest.exists():
        with dest.open("xb") as f:
            f.write(data)
    if dest.read_bytes() != data:
        raise ValueError("Changed feature projection")
    print(check.sha(dest))


def check_live(info, name):
    if info["backbone"] != name or info["ordinary"] != [6, 0] or info["threads"] != 4:
        raise ValueError("Live audit")
    if any(
        max(info[k].values()) >= 1e-7
        for k in ("fullNormalized", "cacheNormalized", "offNormalized")
    ):
        raise ArithmeticError("Block verification")
    if any(
        v["relative"] >= 1e-5 or min(v["norm"]) <= 0 for v in info["gradient"].values()
    ):
        raise ArithmeticError("Gradient verification")


def validate_reader(n, b, digest, x, order):
    name = BONES[b]
    trained = path(5729 + b, "live-" + name)
    source.prev.verify(trained, TRAINED[b])
    info = json.loads(trained.read_text())
    check_live(info["live"], name)
    p = path(n, "infer-" + name)
    run = verify_pair(p)
    check_live(run["live"], name)
    if run["live"]["revision"] != info["live"]["revision"]:
        raise ValueError("Changed model")
    with np.load(p.with_suffix(".npz")) as f, np.load(trained.with_suffix(".npz")) as t:
        for k, val in {
            "name": name,
            "run": n,
            "seeds": live.SEEDS,
            "arms": live.ARMS,
            "inputs": digest,
            "weights": info["raw"],
        }.items():
            np.testing.assert_array_equal(f[k], val)
            np.testing.assert_array_equal(run[k], val)
        np.testing.assert_array_equal(t["batch"], order)
        z, h, pred = f["writes"], f["features"], f["logits"]
        if (
            z.shape != (len(x), 3, 9, 8, 2)
            or pred.shape != (len(x), 3, 9, 3)
            or h.shape != (len(x), 3, 9, 16)
        ):
            raise ValueError("Incomplete evaluation")
        enc, w, bias = t["encoder"], t["weight"], t["bias"]
        for j, m in enumerate((0, 1, 2, 3, 4, 0, 0, 0, 0)):
            inp = np.concatenate([x, np.ones((len(x), 2, 1))], -1)
            if j == 7:
                inp[:, 0, [0, 3]] = inp[:, 0, [3, 0]]
            expected = 0.15 * np.tanh(np.einsum("nti,stij->nsjt", inp, enc[:, m]))
            if j == 6:
                expected[..., 1] = 0
            np.testing.assert_allclose(z[:, :, j], expected, rtol=0, atol=1e-12)
            vec = np.concatenate(
                (expected.reshape(len(x), 3, 16) / 0.1, h[:, :, j]), -1
            )
            computed = np.einsum("nsj,sjk->nsk", vec, w[:, m]) + bias[:, m]
            np.testing.assert_allclose(computed, pred[:, :, j], rtol=0, atol=1e-8)
        np.testing.assert_allclose(h[:, :, 4:7], 0, rtol=0, atol=1e-7)
        a, c = (z[:, :, 3] / 0.1).transpose(3, 0, 1, 2)
        np.testing.assert_allclose(
            h[:, :, 3],
            np.concatenate([a * c, (a + c) / np.sqrt(2)], -1),
            rtol=0,
            atol=1e-10,
        )
        prob = np.exp(pred - pred.max(-1, keepdims=True))
        prob /= prob.sum(-1, keepdims=True)
    return prob, check.sha(p)


def select(means):
    # Pick one direct control on validation across seeds. The product arm
    # trained in the same loop must pass separately in any case.
    options = ("direct", *fit.direct.ARMS)
    return min(options, key=lambda name: means[:, :, ARMS.index(name), 0].mean())


def gates(diff, ci, selected, adequate):
    passed = (diff >= MARGIN) & (ci[..., 0] > 0)

    def all_pass(*names):
        return passed[..., [ARMS.index(a) - 1 for a in names]].all(-1) & adequate

    relation = all_pass("main", "jointOff")
    return np.stack(
        (relation, relation & all_pass("preMLP", "coefficients", "direct", selected)),
        -1,
    )


def metrics(probs, y, start, pr, selected=None):
    act = loss.actions(probs)
    values = loss.score(probs, y)
    np.testing.assert_array_equal(act, values[..., 3].astype(bool))
    np.testing.assert_array_equal(act[..., 0], act[..., 8])
    np.testing.assert_allclose(probs[..., 0, :], probs[..., 8, :], rtol=0, atol=1e-8)
    np.testing.assert_allclose(
        values[..., 0, -1], values[..., 8, -1], rtol=0, atol=1e-8
    )
    means = values.mean(0)
    if selected is None:
        selected = select(means)
    if selected not in ("direct", *fit.direct.ARMS):
        raise ValueError("Invalid control")
    delta = values[..., 1:, 0] - values[..., :1, 0]
    interval = loss.bootstrap(delta, start)
    diff = delta.mean(0)
    adequate = len(y) >= 100 and len(np.unique(start // 3600)) >= 12
    byevent = np.stack(
        [
            values[pr == flag].mean(0)
            if (pr == flag).any()
            else np.full_like(means, -1.0)
            for flag in (False, True)
        ]
    )
    return selected, {
        "probs": probs,
        "values": values,
        "means": means,
        "byEvent": byevent,
        "difference": diff,
        "interval": interval,
        "passed": gates(diff, interval, selected, adequate),
    }


def report(n):
    import hashlib

    v, stats, runs = cohort(n)
    digest = hashlib.sha256(pack(v["x"])).hexdigest()
    with np.load(fit.RAW) as weights, np.load(train.RAW) as tr:
        direct = fit.direct.predict(weights, tr["x"], tr["y"], v["x"], v["recent"])
        predictions, locks = zip(
            *(
                validate_reader(n, b, digest, v["x"], weights["order"])
                for b in range(2)
            ),
            strict=True,
        )
    probs = np.stack([np.concatenate((p, direct), 2) for p in predictions], 1)
    choice = None
    if n == 5732:
        choice = locked_validation()["selected"]
    selected, results = metrics(probs, v["y"], v["start"], v["pr"], choice)
    doc = {
        "run": n,
        "registration": REG,
        "training": fit.LOCK,
        "fitted": FITTED,
        "trained": TRAINED,
        "metadata": runs,
        "inputs": digest,
        "predictions": locks,
        "seeds": live.SEEDS,
        "arms": ARMS,
        "names": BONES,
        "fields": loss.FIELDS,
        "selected": selected,
        "fee": loss.FEE,
        "margin": MARGIN,
        "bootstrapSeed": 573200,
        "draws": 5000,
        "eligible": stats["included"] >= 100 and stats["hours"] >= 12,
        "stats": stats,
        "means": results["means"].tolist(),
        "passRelation": bool(results["passed"][..., 0].all()),
        "passUnique": bool(results["passed"][..., 1].all()),
        "axes": {
            "features": "see R5728 with training scales and limits",
            "probs": "run model seed method duration class",
            "values": "run model seed method field",
            "means": "model seed method field",
            "byEvent": "push then PR as means, -1 if absent",
            "difference/interval": "model seed control minus hidden loss [low high]",
            "passed": "model seed relation/unique",
        },
    }
    if n == 5732:
        doc["validation"] = check.sha(path(5731, "validation"))
    return doc, dict(**v, **results)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=int, choices=tuple(WINDOW))
    parser.add_argument("--features", type=Path)
    cfg = parser.parse_args()
    if cfg.features:
        emit(cfg.run, cfg.features)
    else:
        source.store_results(*report(cfg.run), path(cfg.run, WINDOW[cfg.run]), KEYS)
