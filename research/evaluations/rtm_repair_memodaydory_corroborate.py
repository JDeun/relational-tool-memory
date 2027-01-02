"""Direction-corroborated single-endpoint writes on training A only."""

import json
import sys
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
from rtm_repair_memodaydory_null_audit import row_order
from rtm_repair_memodaydory_site_fit import crossfit, fit

REG = "1d2c2340165fd8a415ca3d22bd70ccfbc862e198"
SEAL = "8f28ac39565b108f6b3f1a2f1c4a2da7c0247e4b599fd280b4ebeea914cde799"
C = 0.25


def select(older, current, r, h):
    if (
        older.shape != (8,)
        or current.shape != (8,)
        or r.shape != (4,)
        or h.ndim != 2
        or h.shape[0] != 8
        or any(
            x.dtype != np.float64 or not np.isfinite(x).all()
            for x in (older, current, r, h)
        )
    ):
        raise ValueError("Invalid inputs")
    strong = (abs(current) >= C).reshape(4, 2)
    single = strong.sum(1) == 1
    ok = (older != 0) & (np.sign(older) == np.sign(current))
    stable = single & (strong & ok.reshape(4, 2)).any(1)
    gate = stable & (abs(r) >= C)
    anchor = np.where(strong, current.reshape(4, 2), 0).sum(1)
    direction = np.sign(anchor) * np.clip(r, -1, 1)
    scale = 0.05 * np.linalg.norm(h, axis=1).reshape(4, 2).min(1)
    a = np.where(gate[:, None] & ~strong, (scale * direction)[:, None], 0.0)
    return {"single": single, "stable": stable, "gate": gate, "a": a.ravel()}


def write(h, w, a):
    if not np.linalg.norm(w) or not (np.linalg.norm(h, axis=1) > 0).all():
        raise ArithmeticError("Degenerate head or state")
    v = w / np.linalg.norm(w)
    delta = a[:, None] * v

    def read(x):
        return (x / np.linalg.norm(x, axis=1)[:, None]) @ w

    before = read(h)
    after = h + delta
    restored = h.copy()
    if not np.array_equal(read(restored + delta), read(after)):
        raise ArithmeticError("Unstable reapplication")
    length2 = (h * h).sum(1) + 2 * a * (h @ v) + a**2 * (v @ v)
    scalar = (h @ w + a * (v @ w)) / np.sqrt(length2)
    return {
        "pre": before,
        "post": read(after),
        "scalar": scalar,
        "reverse": read(h - delta),
        "erased": read(h + np.zeros_like(delta)),
        "reapplied": read(restored + delta),
        "change": np.linalg.norm(after - h, axis=1),
    }


def plan(states, margin, layout, truth):
    rows = row_order(layout)
    y = truth.ravel()[rows]

    def head(j):
        h = states[:8, j].reshape(64, -1)[rows].astype(np.float64)
        p, r, _ = crossfit(h, y)
        return h, p, r

    _, older, _ = head(30)
    h, current, r = head(31)
    _, later, _ = head(33)
    records = []
    for i in range(8):
        train = np.arange(8) != i
        w, _ = fit(h[train], y[train])
        decision = select(older[i], current[i], r[i], h[i])
        read = write(h[i], w, decision["a"])
        records.append({**decision, **read})
    return {
        "older": older,
        "current": current,
        "relation": r,
        "later": later,
        "baseline": margin[:8].ravel()[rows],
        "physical": rows,
        "direct": np.where(abs(later) >= C, later, margin[:8].ravel()[rows]),
        **{key: np.stack([x[key] for x in records]) for key in records[0]},
    }


def audit(data, y):
    if any(not np.isfinite(v).all() for v in data.values()):
        raise ValueError("Nonfinite trace")
    chosen = data["a"] != 0
    if (
        not np.array_equal(chosen.reshape(8, 4, 2).sum(2), data["gate"])
        or (chosen & (abs(data["current"]) >= C)).any()
        or not np.array_equal(chosen, data["change"] > 0)
    ):
        raise ArithmeticError("Nonselective update")
    post, scalar = data["post"], data["scalar"]
    scores = {
        k: (data[k] > 0) == y
        for k in (
            "current",
            "post",
            "scalar",
            "reverse",
            "erased",
            "reapplied",
            "later",
            "baseline",
            "direct",
            "a",
        )
    }
    limit = chosen & ~scores["direct"]
    opportunity = limit.any(1)
    pending = abs(data["later"]) < C
    error = float(abs(post - scalar).max())
    parity = (
        error <= 1e-9
        and abs(data["current"] - data["pre"]).max() <= 1e-9
        and np.array_equal(post > 0, scalar > 0)
        and np.array_equal(abs(post) >= C, abs(scalar) >= C)
        and data["erased"].tobytes() == data["pre"].tobytes()
        and post.tobytes() == data["reapplied"].tobytes()
    )

    def by_batch(mask):
        return np.bincount(data["physical"][mask] // 8, minlength=8).tolist()

    return {
        "counts": {k: int(data[k].sum()) for k in ("single", "stable", "gate")},
        "selected": int(chosen.sum()),
        "selectedByBatch": by_batch(chosen),
        "selectedHits": {k: int(v[chosen].sum()) for k, v in scores.items()},
        "allHits": {k: int(v.sum()) for k, v in scores.items() if k != "a"},
        "eligibleErrorsByScenario": limit.sum(1).tolist(),
        "possibleScenarioGains": int(opportunity.sum()),
        "bestPossibleHits": int((scores["direct"] | chosen).sum()),
        "maxPendingReduction": int((pending & chosen).sum()),
        "pendingByBatch": by_batch(pending),
        "pending": int(pending.sum()),
        "scalarError": error,
        "parity": bool(parity),
        "advance": bool(parity and opportunity.sum() >= 2),
    }


def run(stage, root, out, seal=None):
    from rtm_repair_memodaydory_slope_prepare import design, targets

    layout = design(984101)[1]
    truth = targets(984101)[0]
    meta = {"registration": REG, "parent": SEAL, "threshold": C, "sites": [30, 31, 33]}
    if stage == "collect" and not seal:
        x = io.load(root / "sites.json", SEAL)
        if (
            json.loads((root / "site_scores.json").read_text())["rankedCandidates"][0]
            != 31
        ):
            raise ValueError("Wrong primary site")
        out.mkdir()
        io.save(out / "trust.json", meta, plan(x["states"], x["margin"], layout, truth))
    elif stage == "audit" and seal:
        path = out / "trust.json"
        data = io.load(path, seal)
        if json.loads(path.read_text()) != {
            **meta,
            "raw": io.sha(path.with_suffix(".npz")),
        } or not np.array_equal(data["physical"], row_order(layout)):
            raise ValueError("Protocol mismatch")
        result = audit(data, truth.ravel()[row_order(layout)])
        print(json.dumps({"seal": seal, **result}, allow_nan=False, sort_keys=True))
    else:
        raise ValueError("Unknown stage or missing seal")


if __name__ == "__main__":
    run(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), *sys.argv[4:])
