"""R5735. Transport frozen predictors to a second CI workflow."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_confirmation_source_service_calibrate as cal

score, policy = cal.score, cal.policy
LOCK = "04c2a9fa824e75ee460c66143bf76767316a72ca444a221dca405154ff6d05f5"
RUNS = score.path(5735, "transfer_runs")
DEST = score.path(5735, "transfer")
KEYS = (
    "run",
    "registration",
    "metadata",
    "inputs",
    "predictions",
    "calibration",
    "training",
    "trained",
    "fitted",
    "choice",
    "selected",
    "arms",
    "fields",
    "seeds",
    "names",
    "fee",
    "margin",
    "bootstrapSeed",
    "draws",
)


def filter_training(v, heads, stats):
    keep = ~np.isin(v["head"], heads)
    stats["overlapTraining"] = int((~keep).sum())
    if not keep.any():
        raise ValueError("No unseen service targets")
    if not keep.all():
        for k in v:
            if k not in ("location", "spread", "limits"):
                v[k] = v[k][keep]
        stats["excluded"]["sharedTraining"] = stats["overlapTraining"]
        stats.update(
            included=len(v["head"]),
            pr=int(v["pr"].sum()),
            hours=len(np.unique(v["start"] // 3600)),
            classes=np.bincount(v["y"], minlength=3).tolist(),
        )


def cohort():
    score.source.prev.verify(cal.DEST, LOCK)
    score.source.prev.verify(score.train.DEST, score.fit.LOCK)
    score.source.prev.verify(score.fit.DEST, score.FITTED)
    score.source.prev.verify(policy.FIT, policy.LOCK)
    digest = score.check.sha(RUNS)
    rows = cal.data.read("transfer", RUNS, digest)
    with np.load(cal.DEST.with_suffix(".npz")) as base:
        v, stats = cal.data.materialize("transfer", rows, cal.records(), base)
        age = float(base["ageCut"])
    with np.load(score.train.RAW) as tr:
        filter_training(v, tr["head"], stats)
    for n, name, lock in (
        (5731, "validation", score.VALIDATION),
        (5732, "test", policy.TEST),
    ):
        p = score.path(n, name)
        score.source.prev.verify(p, lock)
        with np.load(p.with_suffix(".npz")) as d:
            stats["overlap" + name.title()] = len(set(d["head"]) & set(v["head"]))
    return v, stats, age, digest


def stricter_gate(results, adequate):
    # Require the nearest-64 control in addition to all R5732 tests.
    j = score.ARMS.index("knn64") - 1
    passes = results["passed"]
    passes[..., 1] &= (
        adequate
        & (results["difference"][..., j] >= score.MARGIN)
        & (results["interval"][..., j, 0] > 0)
    )


def report():
    v, stats, age, metadata = cohort()
    digest = hashlib.sha256(score.pack(v["x"])).hexdigest()
    with np.load(score.fit.RAW) as w, np.load(score.train.RAW) as tr:
        direct = policy.direct.predict(w, tr["x"], tr["y"], v["x"], v["recent"])
        pred, locks = zip(
            *(
                score.validate_reader(5735, b, digest, v["x"], w["order"])
                for b in range(2)
            ),
            strict=True,
        )
    probs = np.stack([np.concatenate((p, direct), 2) for p in pred], 1)
    selected = score.locked_validation()["selected"]
    _, values = score.metrics(probs, v["y"], v["start"], v["pr"], selected)
    eligible = stats["included"] >= 100 and stats["hours"] >= 12
    stricter_gate(values, eligible)
    choices = json.loads(policy.FIT.read_text())["choices"]
    with np.load(policy.FIT.with_suffix(".npz")) as fit:
        np.testing.assert_array_equal(choices["weights"], fit["weights"])
        fallback = policy.fallback(fit, v["x"])
    trust_doc, trust = policy.trust.evaluate_choices(
        {**choices, "ageCut": age},
        {**v, "probs": probs, "fallback": fallback},
        selected,
        ("knn64",),
    )
    doc = {
        "run": 5735,
        "registration": cal.REG,
        "metadata": metadata,
        "inputs": digest,
        "predictions": locks,
        "calibration": LOCK,
        "training": score.fit.LOCK,
        "trained": score.TRAINED,
        "fitted": score.FITTED,
        "choice": policy.LOCK,
        "selected": selected,
        "arms": score.ARMS,
        "fields": score.loss.FIELDS,
        "seeds": score.live.SEEDS,
        "names": score.BONES,
        "fee": score.loss.FEE,
        "margin": score.MARGIN,
        "bootstrapSeed": 573200,
        "draws": 5000,
        "stats": stats,
        "eligible": eligible,
        "passRelation": bool(values["passed"][..., 0].all()),
        "passUnique": bool(values["passed"][..., 1].all()),
        "means": values["means"].tolist(),
        "trust": trust_doc,
        "axes": {
            "primary": "R5732 axes, unique also requires knn64",
            "trust_": "see trust.axes, fallback is row seed class",
            "choices": "validationLoss and gatedLoss from R5733, only ageCut recalibrated",
        },
    }
    return doc, {
        **v,
        **values,
        "fallback": fallback,
        **{"trust_" + k: a for k, a in trust.items()},
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", type=Path)
    dest = parser.parse_args().features
    if dest:
        buf = score.pack(cohort()[0]["x"])
        if not dest.exists():
            with dest.open("xb") as stream:
                stream.write(buf)
        if dest.read_bytes() != buf:
            raise ValueError("Changed transfer projection")
        print(score.check.sha(dest))
    else:
        score.source.store_results(*report(), DEST, KEYS)
