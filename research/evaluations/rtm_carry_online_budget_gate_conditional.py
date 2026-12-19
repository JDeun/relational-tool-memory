"""R5056. Train only where the wait-for-observation policy allows a revision."""

import json
import sys
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_gate_phase as phase
import rtm_carry_online_budget_gate_worst as robust
import torch

fit = robust.fit
t = fit.t
REG = "4674ee4db6b0e76c54ec06da579adb6e8629185f"
LOCK = "38481348d4092fa428cb67a37f27c15ebe8e5f758f5a7c359d05b8526550a2ba"
prepare_all = fit.prepare


def prepare(z, whole):
    p = prepare_all(z, whole)
    live = p["x"][:, 2:4].bool().any(1)
    keep = live[p["rows"]]
    assert live.any() and not live.all()
    rows = live.long().cumsum(0) - 1
    p["rows"] = rows[p["rows"][keep]]
    for key in ("b", "c", "key"):
        p[key] = p[key][keep]
    for key in ("x", "ix", "B", "C"):
        p[key] = p[key][live]
    return p


@torch.no_grad()
def check(old, ref, main):
    error = 0.0
    prior = t.path("5053-gate-phase.json")
    assert t.sha(prior) == ref["source"]
    saved = json.loads(prior.read_text())
    for n in range(8):
        path = fit.data.path(n)
        assert t.sha(path) == old["checks"]["items"][n]["hash"]
        with np.load(path) as z:
            p = prepare(z, main[:24])
        for a, arm in enumerate(t.ARMS):
            for mode in phase.METHODS:
                label = f"5052/{arm}/{mode}"
                src = "internal" if mode in fit.SWAPS else mode
                w = old["weights"][arm][src][n % 4]
                assert n in w["held"] and n not in w["trained"]
                values, _ = fit.evaluate(
                    p,
                    fit.features(p, a, mode),
                    torch.tensor(w["weights"], dtype=torch.float64),
                )
                expected = np.array(saved["scores"][label][n % 4][n])[1:].sum(0)
                error = max(error, float(abs(values - expected).max()))
                if n == 0:
                    v = np.array(saved["scores"][label])
                    avg = (
                        v[np.arange(8) % 4, np.arange(8), 1:]
                        .sum(1)
                        .reshape(2, 4, 24)
                        .mean(1)
                        .ravel()
                    )
                    error = max(
                        error,
                        float(
                            abs(
                                avg - ref["scores"]["observed"]["5052/" + arm][mode]
                            ).max()
                        ),
                    )
    assert error < 1e-12
    print("Frozen replay", error, file=sys.stderr, flush=True)
    return error


def report():
    path = t.path("5055-gate-wait.json")
    assert t.sha(path) == LOCK
    ref = json.loads(path.read_text())
    old = phase.load(t.path("5052-gate-worst.json"))[1]
    assert old["keys"] == ref["keys"]
    main = np.array([k.endswith("/all") for k in old["keys"]])
    error = check(old, ref, main)
    checks = []
    with (
        patch.object(fit, "prepare", prepare),
        patch.object(fit, "learn", robust.train_folds(torch.from_numpy(main), checks)),
    ):
        doc = fit.report(t.ROOT)
    for arm, r in doc["results"].items():
        original = ref["scores"]["observed"]["5052/" + arm]
        baseline = ref["results"]["observed/5052/" + arm]
        cur = np.array(doc["scores"][arm]["internal"]["means"])
        for key, v in original.items():
            if key.startswith("wait/") or key in ("fixedOnly", "internal"):
                title = key if key != "internal" else "beforeTraining"
                delta = cur[main] - np.array(v)[main]
                r["wins"][title] = int((delta > fit.TOL).sum())
                r["ties"][title] = int((abs(delta) <= fit.TOL).sum())
        r["priorGain"] = baseline["gain"]
        r["priorWorst"] = baseline["worst"]
        r["worst"] = float(max(0, -cur[~main].min()))
        r["pass"] = (
            not r["losses"]
            and min(v for k, v in r["wins"].items() if k != "beforeTraining") == 8
        )
    doc.update(
        run=5056,
        registration=REG,
        source=LOCK,
        temperature=robust.TAU,
        uniformError=max(checks),
        replayError=error,
        checksRun=len(checks),
    )
    return doc


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(4)
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
