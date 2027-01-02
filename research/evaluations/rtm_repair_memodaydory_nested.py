"""Outer-scenario exclusion with seven inner folds for layer-31 write strength."""

import json
import sys
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_corroborate as prev

REG = "646835fd1edc6e099daa5b1cc118d48a9eb488a5"
META = {
    "registration": REG,
    "parent": prev.SEAL,
    "sites": [30, 31, 33],
    "anchor": prev.C,
    "inner": 7,
}


def scaled(old, score, r, h, t):
    if not np.isfinite(t) or t < 0:
        raise ValueError("Invalid scale")
    decision = prev.select(old, score, r, h)
    gate = decision["stable"] & (r != 0) & (t > 0)
    strong = (abs(score) >= prev.C).reshape(4, 2)
    relation = r / np.hypot(r, t) if t else np.zeros(4)
    lengths = np.linalg.norm(h, axis=1).reshape(4, 2).min(1)
    anchor = np.where(strong, score.reshape(4, 2), 0).sum(1)
    unit = np.sign(anchor) * relation
    a = np.where(gate[:, None] & ~strong, (0.05 * lengths * unit)[:, None], 0.0)
    return {
        **decision,
        "gate": gate,
        "a": a.ravel(),
        "scaled": relation,
        "scale": np.float64(t),
    }


def plan(x, layout, truth):
    data = prev.plan(x["states"], x["margin"], layout, truth)
    rows = data["physical"]
    h = x["states"][:8, 31].reshape(64, -1)[rows].astype(float)
    y = truth.ravel()[rows]
    records = []
    for i in range(8):
        keep = np.arange(8) != i
        train, labels = h[keep], y[keep]
        _, inner, _ = prev.crossfit(train, labels)
        t = np.sqrt(np.mean(inner**2))
        w, _ = prev.fit(train, labels)
        z = scaled(data["older"][i], data["current"][i], data["relation"][i], h[i], t)
        records.append({**z, "innerScores": inner, **prev.write(h[i], w, z["a"])})
    data.update({k: np.stack([row[k] for row in records]) for k in records[0]})
    return data


def audit(z, y):
    out = prev.audit(z, y)
    chosen = z["a"] != 0
    direct = z["direct"] > 0
    sent = np.where(chosen, z["a"] > 0, direct)
    checks = {}
    for label, bits in (("direct33", direct), ("transfer", sent)):
        errors = (chosen & (bits != y)).sum(1)
        checks[label] = {
            "hits": int((bits == y).sum()),
            "errorsInReach": errors.tolist(),
            "bestLeaveOneOutGain": (errors.sum() - errors).tolist(),
        }
    out.update(
        controls=checks,
        scales=z["scale"].tolist(),
        advance=bool(
            out["parity"]
            and chosen.any()
            and all(min(c["bestLeaveOneOutGain"]) > 0 for c in checks.values())
        ),
    )
    return out


def main(stage, root, out, seal=None):
    from rtm_repair_memodaydory_slope_prepare import design, targets

    layout = design(984101)[1]
    truth = targets(984101)[0]
    path = out / "nested.json"
    if stage == "collect" and not seal:
        x = io.load(root / "sites.json", prev.SEAL)
        out.mkdir()
        io.save(path, META, plan(x, layout, truth))
    elif stage == "audit" and seal:
        z = io.load(path, seal)
        if json.loads(path.read_text()) != {
            **META,
            "raw": io.sha(path.with_suffix(".npz")),
        } or not np.array_equal(z["physical"], prev.row_order(layout)):
            raise ValueError("Wrong inputs")
        np.testing.assert_allclose(
            z["scale"],
            np.sqrt((z["innerScores"] ** 2).mean((1, 2))),
            atol=1e-14,
            rtol=0,
        )
        result = audit(z, truth.ravel()[z["physical"]])
        print(json.dumps({"seal": seal, **result}, sort_keys=True, allow_nan=False))
    else:
        raise ValueError("Expected collection or sealed audit")


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), *sys.argv[4:])
