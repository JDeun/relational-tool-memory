"""R5604. Fixed-penalty singular-value analysis of both R5603 readers."""

import json

import numpy as np
import rtm_carry_online_budget_confirmation_validity as base
import torch

from research.runtime import rtm_validity_svd as ridge

REG = "82ca5df499d2859538685d22451661c621cf4347"
SOURCE = "3fc3b2002fb1c585e9f03d610e5e2e2053ea391f5c90406ea53816d4f7f59ce3"
DEST = base.ROOT / "rtm-autoresearch-5604-confirmation-validity-penalty.json"
PENALTIES = (1e-4, 1e-6, 1e-8, 1e-10)
PRIMARY = 2


def fit_grid(x, mass, y):
    w = np.broadcast_to(mass[:2, None, None, :], (2, 2, 3, 16)).ravel() / 12
    train = x[:2, :2].reshape(-1, x.shape[-1])
    return ridge.fit(train, w, np.tile(y, 12), PENALTIES)


def run(features, args, old):
    rows = [{"metrics": {}, "fit": {}, "predictions": {}} for _ in PENALTIES]
    error = 0.0
    for n, x in zip(base.NAMES, features, strict=True):
        for j, head in enumerate(fit_grid(x, *args[:2])):
            p = ridge.predict(x, head)
            if j == 0:
                error = max(error, float(abs(p - old["predictions"][n]).max()))
            rows[j]["metrics"][n] = base.score.metrics(p, *args)
            rows[j]["predictions"][n] = p.tolist()
            rows[j]["fit"][n] = head
            if n == "hidden":
                off = float(ridge.predict(np.zeros(x.shape[-1]), head))
                rows[j]["metrics"]["off"] = base.score.metrics(off, *args)
                if j == 0:
                    error = max(error, abs(off - old["fit"][n]["off"]))
    assert error < 1e-8
    return rows, error


def summary(seq):
    avg = {}
    for n in (*base.NAMES, "off"):
        values = [q["metrics"][n] for q in seq]
        avg[n] = {
            k: np.mean([a[k] for a in values], 0).tolist()
            for k in ("brier", "excess", "flip")
        }
        for k in ("restoreError", "placeboError", "decompositionError"):
            avg[n][k] = max(a[k] for a in values)
    return avg


def assess(seq, old):
    avg = summary(seq)
    improvement = np.array(
        [
            o["metrics"]["hidden"]["brier"][0][1]
            - v["metrics"]["hidden"]["brier"][0][1]
            for v, o in zip(seq, old, strict=True)
        ]
    )
    without = (improvement.sum() - improvement) / (len(seq) - 1)
    checks = base.assess(avg)
    after = avg["hidden"]["brier"][0][1]
    direct = {
        n: after < avg[n]["brier"][0][1] for n in ("outer", "coefficients", "preMLP")
    }
    return {
        "average": avg,
        "writers": seq,
        "checks": checks,
        "betterThan": direct,
        "gain": float(improvement.mean()),
        "excludingGain": without.tolist(),
        "pass": bool(
            all(checks.values()) and improvement.mean() > 0 and without.min() > 0
        ),
    }


@torch.no_grad()
def report():
    assert (
        base.run.read.sha(base.DEST) == SOURCE
        and base.run.read.sha(base.source.DEST) == base.run.LOCK
    )
    parent = json.loads(base.DEST.read_text())
    with np.load(base.source.DEST) as f:
        e, _, r, q = f["bits"]
        args = f["mass"], f["labels"], f["target"], e, r, q
    doc = {
        "run": 5604,
        "registration": REG,
        "source": SOURCE,
        "penalties": PENALTIES,
        "primaryIndex": PRIMARY,
        "axes": parent["axes"],
    }
    for name in base.READS:
        old = parent[name]["writers"]
        all_rows = [
            run(x, args, o) for x, o in zip(base.trials(name), old, strict=True)
        ]
        rows = [assess([d[j] for d, _ in all_rows], old) for j in range(len(PENALTIES))]
        residual = max(
            h["stationarity"]
            for entry in rows
            for d in entry["writers"]
            for h in d["fit"].values()
        )
        doc[name] = {
            "results": rows,
            "replayError": max(e for _, e in all_rows),
            "maxResidual": residual,
            "pass": rows[PRIMARY]["pass"],
        }
    doc["pass"] = all(doc[name]["pass"] for name in base.READS)
    return doc


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    doc = report()
    data = (
        json.dumps(doc, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"
    )
    if not DEST.exists():
        with DEST.open("x") as f:
            f.write(data)
    assert DEST.read_text() == data
    print(base.run.read.sha(DEST))
    print("improved", doc["pass"])
