"""Retrospective trust diagnostic on the immutable A correction archive only."""

import json
import sys
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_slope_correction as prior
from rtm_repair_memodaydory_slope_gain import gains
from rtm_repair_memodaydory_slope_sign_enum import exhaustive

REG = "cce9b733aab5c7e4aa7b707d11106a07a327f3ad"
ARCHIVE = io.ROOT / "rtm-dory2-slope-correction-ffb94ce63" / "correction.json"
SEAL = "bc50ee9ce75bea7ce8d1b07368d4dfef111269650a22d1245f097a14f60a9a5a"
METHODS = ("write", "average", "proxy")


def manifest():
    return {
        "registration": REG,
        "archive": SEAL,
        "source": prior.A_SEAL,
        "methods": list(METHODS),
        "perFold": 106,
        "budget": 1,
        "threshold": 0,
        "absoluteCheck": 1e-10,
    }


def project(c, codes, held):
    bit = np.arange(4)
    y = (codes[:, None] >> bit) & 1
    fixed = c[np.arange(8)[:, None], bit, y].sum(1)
    fixed[held] = 0
    return fixed


def decide(c, codes, held):
    if not (codes[held] == 16 and np.count_nonzero(codes >= 16) == 1):
        raise ValueError("Expected a single omitted situation")
    fixed = project(c, codes, held)
    alternatives = np.minimum(0.0, c.min(2).sum(1))
    lower = np.zeros((8, 3), np.float64)
    for j in range(8):
        if j != held:
            lower[j] = np.delete(fixed, j, axis=0).sum(0) + alternatives[j]
    eligible = np.where(np.arange(8)[:, None] != held, lower, np.inf)
    selected = np.where(eligible.min(0) <= 0, eligible.argmin(0), -1)
    return lower, selected


def available(env, held):
    # Exclude actual held-out observations, including the derivative. Retain
    # only the structural IDs needed to index the paired translation array.
    hidden = env[4] == held
    return (
        *[np.where(hidden.reshape((-1,) + (1,) * (x.ndim - 1)), 0, x) for x in env[:4]],
        *env[4:],
    )


def load_inputs():
    archive = io.load(ARCHIVE, SEAL)
    inputs, _, original, _ = prior.source()
    index = np.arange(185, 1089).reshape(8, 113)
    states = archive["states"][index]
    indices = index[(states == 16).sum(2) == 1].reshape(8, 106)
    codes = archive["states"][indices]
    for held, row in enumerate(codes):
        if not (row[:, held] == 16).all() or len(np.unique(row, axis=0)) != 106:
            raise ValueError("Unexpected archived design")
        changed = (row != original).sum(1)
        if changed[0] != 1 or not (changed[1:] == 2).all():
            raise ValueError("Inconsistent amendments")
    return inputs, original, codes, indices, archive


def freeze(inputs, codes, indices, archive):
    # Reproduce all original coefficient triplets before computing any bounds.
    bank = prior.build(inputs, 0)
    result = []
    for snapshot, i in zip(codes.reshape(-1, 8), indices.ravel(), strict=True):
        params = bank.apply(snapshot)
        if not np.array_equal(prior.digest(params), archive["hashes"][i, 0]):
            raise ValueError("Not the frozen coefficients")
        result.append(params)
    return result


def run(inputs, codes, frozen, *, check=False):
    lower = np.empty((8, 106, 8, 3), np.float64)
    choices = np.empty((8, 106, 3), np.int64)
    verified = np.empty((8, 106, 3), np.float64) if check else None
    worst = 0.0
    for i, row in enumerate(codes):
        env = available(inputs, i)
        for j, s in enumerate(row):
            c = gains(env, frozen[106 * i + j])
            lower[i, j], choices[i, j] = decide(c, s, i)
            if check:
                exact = exhaustive(c, s, i)
                diff = float(abs(exact - lower[i, j]).max())
                if diff > 1e-10 or not np.array_equal(exact > 0, lower[i, j] > 0):
                    raise ArithmeticError("Counterfactual disagreement")
                worst = max(worst, diff)
                verified[i, j] = project(c, row[0], i).sum(0)
    if not np.isfinite(lower).all():
        raise ValueError("Nonfinite lower bound")
    return {"lower": lower, "choices": choices}, verified, worst


def collect(folder):
    folder.mkdir(parents=True, exist_ok=False)
    inputs, _, codes, indices, archive = load_inputs()
    frozen = freeze(inputs, codes, indices, archive)
    raw, _, _ = run(inputs, codes, frozen)
    io.save(
        folder / "protect.json",
        {**manifest(), "numpy": np.__version__},
        {**raw, "indices": indices},
    )


def summarize(codes, raw, training, heldout):
    lower = raw["lower"]
    selected = raw["choices"]
    checked = selected >= 0
    found = np.zeros_like(checked)
    used = np.ones_like(checked)
    for i, j, k in zip(*np.nonzero(checked), strict=True):
        q = selected[i, j, k]
        if q == i:
            raise ValueError("Queried excluded scenario")
        found[i, j, k] = codes[i, j, q] != codes[i, 0, q]
        if found[i, j, k]:
            used[i, j, k] = training[i, 0, k] > 0
        else:
            keep = (np.arange(8) != q) & (np.arange(8) != i)
            used[i, j, k] = bool((lower[i, j, keep, k] > 0).all())
    actual = np.where(found, training[:, :1], training)
    later = np.where(used, np.where(found, heldout[:, :1], heldout), 0.0)
    risk = heldout <= 0
    witnesses = []
    for i, j in zip(*np.nonzero(risk.any(2)), strict=True):
        wrong = np.flatnonzero(codes[i, j] != codes[i, 0])
        witnesses.append(
            {
                "held": int(i),
                "changed": int(wrong[0]) if len(wrong) else None,
                "checks": selected[i, j].tolist(),
                "corrected": found[i, j].tolist(),
                "use": used[i, j].tolist(),
                "old": heldout[i, j].tolist(),
                "after": later[i, j].tolist(),
                "lowest": np.delete(lower[i, j], i, axis=0).min(0).tolist(),
            }
        )

    def count(x):
        return x.sum((0, 1)).tolist()

    return {
        "checks": count(checked),
        "originalChecks": count(checked[:, :1]),
        "corrections": count(found),
        "use": count(used),
        "skip": count(~used),
        "missedBenefit": count(~used & ~risk),
        "trainingNonPositive": count(training <= 0),
        "trainingFailures": count(used & (actual <= 0)),
        "heldOutNonPositive": count(risk),
        "heldOutFailures": count(used & (later <= 0)),
        "rescued": count(risk & (later > 0)),
        "withheldRisk": count(risk & ~used),
        "sumBefore": heldout.sum((0, 1)).tolist(),
        "sumAfter": later.sum((0, 1)).tolist(),
        "witnesses": witnesses,
    }


def audit(folder, seal):
    path = folder / "protect.json"
    raw = io.load(path, seal)
    info = json.loads(path.read_text())
    if not info.pop("numpy") or not info.pop("raw") or info != manifest():
        raise ValueError("Protocol mismatch")
    inputs, _, codes, indices, archive = load_inputs()
    frozen = freeze(inputs, codes, indices, archive)
    repeat, training, error = run(inputs, codes, frozen, check=True)
    for k, v in {**repeat, "indices": indices}.items():
        np.testing.assert_array_equal(raw[k], v, strict=True)
    heldout = -archive["derivatives"].reshape(-1, 5)[indices - 185, :3]
    return {
        "seal": seal,
        "exactSigns": True,
        "maxError": error,
        "matched": len(frozen),
        **summarize(codes, raw, training, heldout),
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
