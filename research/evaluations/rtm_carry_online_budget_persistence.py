"""R3745-3756. Separate aliasing across paths from holding a write too long."""

import json
from collections import defaultdict
from fractions import Fraction as F

import numpy as np
import rtm_carry_online_budget_reachability as old
import torch

score = old.score
PATH = old.ROOT / "rtm-autoresearch-3744-reachability.json"
LOCK = "97d906599618f96878377323e35a77647f226c7f7ccdd511f7974d10697ec58a"
BINARY = ("immediate", "conflict")


def rational(y, p, s, q, w, idx, mask):
    # Independent, exact weighted least squares across requests sharing one read.
    groups = defaultdict(list)
    take = mask[:, None, :] & (w[..., None] > 0) & ((p != s) | (p != q))
    for h, j, k in zip(*np.where(take), strict=True):
        target = int(y[h, k])
        a, b, c = [F(float(z[h, j, k])) for z in (p, s, q)]
        groups[int(idx[h, j, k])].append(
            (F(float(w[h, j])), target - a, target - b, c - b)
        )
    result = F(0)
    for rows in groups.values():
        den = sum(m * d**2 for m, _, _, d in rows)
        num = sum(m * r * d for m, _, r, d in rows)
        ratio = max(0, min(1, num / den)) if den else 0
        result += sum(m * (base**2 - (r - ratio * d) ** 2) for m, base, r, d in rows)
    return result / int(mask.sum())


def representations(doc, n, t, steps, p, ab, q):
    arrival = steps[:, 5] + 2
    next_step = steps[:, 6]
    np.testing.assert_array_equal(doc[f"{n}_refresh_use"], next_step > arrival)
    ids = old.keys(doc, n, t, next_step)
    time = np.arange(64)
    read = (next_step[:, None] > arrival[:, None]) & (time >= next_step[:, None])
    age = (time - np.where(read, next_step[:, None], arrival[:, None]))[:, None]
    active = age >= 0
    assert (
        not np.where(active, 0, p - ab).any() and not np.where(active, 0, p - q).any()
    )
    idx = np.arange(256 * 9).reshape(256, 9, 1) * 2 + read[:, None]
    assert idx.shape == ids.shape
    # A path and a read event fix the prior key, even when some events coincide.
    for flag in (True, False):
        mask = active & (read[:, None] == flag)
        left = np.where(mask, ids, 10000).min(-1)
        right = np.where(mask, ids, -1).max(-1)
        assert np.all((left == right) | (right < 0))
    before = ab - p
    after = q - ab
    conflict = (before * after < 0) & (abs(before) > 1e-12) & (abs(after) > 1e-12)
    return {
        "same": ids,
        "pathRead": idx,
        "elapsed": 64 * ids + age.clip(0),
        "immediate": 2 * ids + (age == 0),
        "sign": 3 * ids + np.sign(after).astype(int) + 1,
        "conflict": 2 * ids + conflict,
        "fallback": ids,
    }


def compare(panel, meta, doc, i, ref):
    n, one, two, w, y, step, *_ = panel
    assert n == meta[0] == score.factor.RUNS[i]
    ab = score.study.cross_predictions(i)[0]
    num, lock = score.factor.alignment.SOURCES[i]
    source = old.ROOT / f"rtm-autoresearch-{num}-pool-inputs.npz"
    assert score.factor.seal.sha(source) == lock
    with np.load(source) as raw:
        steps = raw["steps"]
    np.testing.assert_array_equal(step, steps[:, 6])
    rows = {}
    checks = []
    for t, schedule in enumerate(score.factor.seal.SCHEDULES):
        p, s, q = one[t], ab[t], two[t]
        bank = representations(doc, n, t, steps, p, s, q)
        for j, env in enumerate(("usual", "shifted")):
            for part, flag in meta[2].items():
                key = f"{n}/{env}/{schedule}/{part}"
                mask = flag & (np.arange(256)[:, None] // 128 == j)
                orig = ref["rows"][key]
                record = {}
                for name, idx in bank.items():
                    left, right = (
                        (p, s + 0.8 * (q - s)) if name == "fallback" else (s, q)
                    )
                    args = y, p, left, right, w[t], idx, mask
                    result = old.exact(*args)
                    if name == "same":
                        assert result == orig
                    if key in ref["keyImpossible"]:
                        alt = rational(*args)
                        checks.append(abs(float(alt) - result["byInputUpper"]))
                        assert (alt < 0) == result["inputNegative"]
                    bound = result["byInputUpper"]
                    if name == "fallback":
                        assert bound >= 0
                    else:
                        assert (
                            orig["byInputLower"] - 1e-15
                            <= bound
                            <= orig["request"] + 1e-15
                        )
                    record[name] = bound
                assert record["elapsed"] + 1e-15 >= record["immediate"]
                rows[key] = {
                    **record,
                    "aliasing": record["pathRead"] - record["same"],
                    "holding": orig["request"] - record["pathRead"],
                    "request": orig["request"],
                }
    return rows, checks


def report():
    assert score.factor.seal.sha(PATH) == LOCK
    ref = json.loads(PATH.read_text())
    assert len(ref["keyImpossible"]) == 2
    doc = old.checked_inputs()
    rows = {}
    checks = []
    for i, (panel, meta) in enumerate(
        zip(score.prior.panels(), score.study.old.metadata(), strict=True)
    ):
        group, errors = compare(panel, meta, doc, i, ref)
        rows.update(group)
        checks.extend(errors)
    assert set(rows) == set(ref["rows"]) and len(checks) == 14 and max(checks) < 1e-15
    original = ref["keyImpossible"]
    guards = [k for k in rows if not k.endswith("/all")]
    assert len(guards) == 60
    fails = {
        name: [k for k in guards if rows[k][name] < -old.EPS]
        for name in (
            "same",
            "pathRead",
            "immediate",
            "elapsed",
            "sign",
            "conflict",
            "fallback",
        )
    }
    eligible = [
        name
        for name in BINARY
        if all(rows[k][name] > old.EPS for k in original)
        and all(rows[k][name] + old.EPS >= rows[k]["same"] for k in guards)
    ]
    return {
        "run": 3756,
        "registration": "c3b76ef6",
        "source": LOCK,
        "rows": rows,
        "negative": fails,
        "binary": eligible,
        "rationalChecks": len(checks),
        "maxError": max(checks),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), indent=2, sort_keys=True, allow_nan=False))
