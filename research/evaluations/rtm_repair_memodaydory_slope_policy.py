"""One check per uncertain history with independent sign and deletion alternatives."""

import json
import sys
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
from rtm_repair_memodaydory_slope_enumerate import brute
from rtm_repair_memodaydory_slope_guard import bounds, select
from rtm_repair_memodaydory_slope_world import worlds

REG = "899ef527b1c67f4ebd304a5be3c7a0070b3648a6"
SEEDS = (984311, 984312)
N = 2048
CONDITIONS = (
    "clean",
    "one",
    "largeClean",
    "largeWrong",
    "otherWrong",
    "twoWrong",
    "drift",
)
SELECTORS = ("bound", "norm", "disagreement")
METHODS = (
    "zero",
    "sum",
    "bound",
    "norm",
    "disagreement",
    "boundGuard",
    "normGuard",
    "disagreementGuard",
)


def manifest():
    return {
        "registration": REG,
        "seeds": list(SEEDS),
        "episodes": N,
        "conditions": list(CONDITIONS),
        "methods": list(METHODS),
        "selectors": list(SELECTORS),
        "width": 16,
        "budget": 1,
    }


def choose(x):
    # All three rules use the same trigger. No access to truth or future.
    total, lower = bounds(x)
    group = x.sum(2)
    q = select(lower)
    choose_norm = np.einsum("nsd,nsd->ns", group, group).argmax(axis=1)
    agree = np.einsum("nsd,nsd->ns", group, total[:, None, :] - group)
    ids = np.stack((q, choose_norm, agree.argmin(axis=1)), axis=1)
    ids[q < 0] = -1
    # For a negative verification, all scenarios except the checked one remain possible.
    risk = lower <= 0
    safe = risk.sum(1)[:, None] == risk.astype(np.int64)
    return total, lower, safe, ids


def observe(truth, index):
    idx = np.flatnonzero(index >= 0)
    return truth[idx, index[idx]].copy()


def decide(x, total, safe, ids, read):
    n = len(total)
    vectors = np.zeros((n, len(METHODS), total.shape[1]), np.int64)
    vectors[:, 1] = total
    amended = np.zeros((n, 3), bool)
    for k, j in enumerate(ids.T):
        rows = np.flatnonzero(j >= 0)
        received = read(j)
        current = x[rows, j[rows]]
        if (
            received.shape != current.shape
            or received.dtype != current.dtype
            or (received < -10000).any()
            or (received > 10000).any()
        ):
            raise ValueError("Expected one bounded observation per check")
        # At zero margin a bit can only stay, reverse, or disappear with the entire group.
        aligned = ((received == current).all(-1) | (received == -current).all(-1)).all(
            -1
        )
        if not (aligned | (~received.any(axis=(1, 2)))).all():
            raise ValueError("Unsupported correction")
        amended[rows, k] = (received != current).any(axis=(1, 2))
        use = np.ones(n, bool)
        use[rows] = amended[rows, k] | safe[rows, j[rows]]
        updated = total.copy()
        updated[rows] += (received - current).sum(1)
        vectors[:, 2 + k] = updated
        vectors[:, 5 + k] = np.where(use[:, None], updated, 0)
    return vectors, amended


def record(x, truth):
    total, lower, safe, ids = choose(x)
    vectors, amended = decide(x, total, safe, ids, lambda j: observe(truth, j))
    return {
        "total": total,
        "lower": lower,
        "safe": safe,
        "ids": ids,
        "vectors": vectors,
        "amended": amended,
    }


def collect(folder):
    folder.mkdir(exist_ok=False, parents=True)
    raw = {}
    for s, seed in enumerate(SEEDS):
        for name, truth, x, _ in worlds(seed, N):
            result = record(x, truth)
            for k, a in result.items():
                raw[f"{s}_{name}_{k}"] = a
    io.save(folder / "guard.json", {**manifest(), "numpy": np.__version__}, raw)


def independent(x, safe):
    # Generate each alternative policy explicitly without calling choose or decide.
    g = x.sum(2)
    bad = ~safe.all(1)
    index = np.flatnonzero(bad)
    longest = np.sum(g * g, axis=2).argmax(1)
    contrast = np.array(
        [(g[:, i] * np.delete(g, i, axis=1).sum(1)).sum(1) for i in range(8)]
    ).argmin(0)
    return index, longest, contrast


def verify(x, truth, raw):
    total, lower, safe = brute(x)
    for k, v in (("total", total), ("lower", lower), ("safe", safe)):
        np.testing.assert_array_equal(raw[k], v, strict=True)
    risk = (lower <= 0).sum(1)
    if not np.array_equal(safe.sum(1), np.where(risk == 0, 8, risk == 1)):
        raise ValueError("Unsafe single check certificate")
    idx, longest, conflict = independent(x, safe)
    ids = np.full((len(x), 3), -1, np.int64)
    ids[idx] = np.column_stack((lower.argmin(1), longest, conflict))[idx]
    np.testing.assert_array_equal(ids, raw["ids"], strict=True)
    np.testing.assert_array_equal(
        raw["vectors"][:, 0], np.zeros_like(total), strict=True
    )
    np.testing.assert_array_equal(raw["vectors"][:, 1], total, strict=True)
    for k, j in enumerate(ids.T):
        y = x.copy()
        y[idx, j[idx]] = truth[idx, j[idx]]
        corrected = np.any(x != y, axis=(1, 2, 3))
        np.testing.assert_array_equal(corrected, raw["amended"][:, k], strict=True)
        v = y.sum(axis=(1, 2))
        np.testing.assert_array_equal(v, raw["vectors"][:, k + 2], strict=True)
        v[idx[~(safe[idx, j[idx]] | corrected[idx])]] = 0
        np.testing.assert_array_equal(v, raw["vectors"][:, k + 5], strict=True)
    return risk


def score(truth, future, raw):
    v = raw["vectors"]
    norm = np.linalg.norm(v.astype(float), axis=-1)
    train = (v * truth.sum((1, 2))[:, None]).sum(-1)
    new = (v * future[:, None]).sum(-1)
    use = norm > 0
    value = np.divide(new, norm, out=np.zeros_like(norm), where=use)
    return {
        "used": use.sum(0).tolist(),
        "abstained": (~use).sum(0).tolist(),
        "checks": (raw["ids"] >= 0).sum(0).tolist(),
        "corrections": raw["amended"].sum(0).tolist(),
        "trainingFailures": ((train <= 0) & use).sum(0).tolist(),
        "futureFailures": ((new <= 0) & use).sum(0).tolist(),
        "futureMean": value.mean(0).tolist(),
    }


def audit(folder, seal):
    path = folder / "guard.json"
    raw = io.load(path, seal)
    info = json.loads(path.read_text())
    if not info.pop("raw") or not info.pop("numpy") or info != manifest():
        raise ValueError("Protocol mismatch")
    reports = []
    for s, seed in enumerate(SEEDS):
        conditions = {}
        for name, truth, x, future in worlds(seed, N):
            row = {
                k: raw.pop(f"{s}_{name}_{k}")
                for k in ("total", "lower", "safe", "ids", "vectors", "amended")
            }
            risk = verify(x, truth, row)
            conditions[name] = {
                "riskCounts": np.bincount(risk, minlength=9).tolist(),
                **score(truth, future, row),
            }
        if tuple(conditions) != CONDITIONS:
            raise ValueError("Incorrect environment order")
        if not np.array_equal(
            conditions["largeClean"]["futureMean"],
            -np.array(conditions["drift"]["futureMean"]),
        ):
            raise ValueError("Unobservable drift control failed")
        values = np.array([v["futureMean"] for v in conditions.values()])[:5].mean(0)
        failures = np.array([v["trainingFailures"] for v in conditions.values()])[
            :5
        ].sum(0)
        reports.append(
            {
                "seed": seed,
                "conditions": conditions,
                "average": values.tolist(),
                "guarantee": bool((failures[5:] == 0).all()),
                "lead": bool(values[5] > np.delete(values, 5).max()),
            }
        )
    if raw:
        raise ValueError("Extra records")
    return {
        "seal": seal,
        "reports": reports,
        "exact": True,
        "guarantee": all(r["guarantee"] for r in reports),
        "uniqueImprovement": all(r["lead"] for r in reports),
    }


if __name__ == "__main__":
    if sys.argv[1] == "collect" and len(sys.argv) == 3:
        collect(Path(sys.argv[2]))
    elif sys.argv[1] == "audit" and len(sys.argv) == 4:
        print(
            json.dumps(
                audit(Path(sys.argv[2]), sys.argv[3]), sort_keys=True, allow_nan=False
            )
        )
    else:
        raise SystemExit("Expected collect FOLDER or audit FOLDER SHA256")
