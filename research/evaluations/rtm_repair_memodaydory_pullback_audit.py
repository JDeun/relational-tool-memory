"""Post-seal checks for the three independent stages of the derivative study."""

import json
import sys
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_pullback_run as run
import torch
from rtm_repair_memodaydory_cut_audit import amplitudes, tally
from rtm_repair_memodaydory_cut_frontier import frontier
from rtm_repair_memodaydory_pullback_fit import diagnostics
from rtm_repair_memodaydory_site_audit import identical, primal, unit


def close(x, y):
    np.testing.assert_allclose(x, y, rtol=1e-11, atol=1e-11)


def error(observed, ref):
    return float(
        (abs(observed.astype(float) - ref) / (1.0 + abs(ref))).max(initial=0.0)
    )


def inspect_direction(a, J, v, s, z):
    d = diagnostics(a, J, v, s)
    delta = z - s
    linear = a * (J @ v)
    expected = abs(s + linear) >= run.THRESHOLD
    orig = abs(s) >= run.THRESHOLD
    actual = abs(z) >= run.THRESHOLD
    distance = abs(abs(s) - run.THRESHOLD)
    reachable = abs(a) * np.linalg.norm(J, axis=-1) >= distance
    d.update(
        actualAdd=int((actual & ~orig).sum()),
        actualLose=int((~actual & orig).sum()),
        linearDisagreements=int((expected != actual).sum()),
        changesBeyondLinearBound=int(((actual != orig) & ~reachable).sum()),
        maxRemainder=float(abs(delta - linear).max()),
        actualEnergy=float((delta**2).sum()),
        actualSlope=run.base.slope(a, delta),
    )
    return d


def verify_train(t, p):
    j, k = map(run.SITE.index, run.PLANS[p])
    h, g = t["states"][:, j], t["states"][:, k]
    d = run.base.group(t, f"p{p}")
    w, r, b = run.base.heads(t, run.PLANS[p])
    a = amplitudes(h, w, r)
    close(d["a"], a)
    J = d["J"]
    s = unit(g.astype(float)) @ b
    vs = d["v"]
    close(vs[0], unit(w))
    total = (a * a).sum()
    signed = np.einsum("ij,ijk->k", a * a, J)
    close(vs[1], unit(signed))
    close(d["slope"], float(np.linalg.norm(signed) / total) if total else 0.0)
    weighted = (a[..., None] * J).reshape(-1, J.shape[-1])
    biggest = np.linalg.eigvalsh(weighted.T @ weighted)[-1]
    close(np.linalg.norm(vs[2]), float(biggest > 0))
    close(np.linalg.norm(weighted @ vs[2]) ** 2, biggest)
    if vs[1] @ vs[2] < -1e-11:
        raise ArithmeticError("Wrong orientation")
    train = {}
    for i, v in enumerate(vs):
        identical(h, d["h"][i])
        q = unit(d["g"][i].astype(float)) @ b
        shifts = np.stack(
            [(q - s).ravel(), (d["end"][i].astype(float) - t["end"]).ravel()], 1
        )
        close(
            d["coefs"][i], np.linalg.lstsq(a.reshape(-1, 1), shifts, rcond=None)[0][0]
        )
        train[run.ARMS[i]] = inspect_direction(a, J, v, s, q)
    return {
        "directions": train,
        "cosines": (vs @ vs.T).tolist(),
        "slopes": d["coefs"].tolist(),
        "firstError": error(d["first"], h),
        "lateError": error(d["late"], g),
    }


def control(arm, z, a, v, b, d, fallback):
    u = unit(z)
    q = u @ b
    if arm == "projected":
        q = unit(z + a[..., None] * v) @ b
    elif arm == "tangent":
        q += a * ((v @ b) - q * (u @ v)) / np.linalg.norm(z, axis=-1)
    elif arm == "slope":
        q += a * d["slope"]
    elif arm.startswith("fit"):
        x, y = d["coefs"][int(arm[-1])]
        q += x * a
        fallback += y * a
    return q, fallback


def audit_plan(t, e, d, p, y, name):
    plan = run.PLANS[p]
    stop = plan[1]
    data = run.base.group(t, f"p{p}")
    full = run.base.group(e, f"p{p}_full")
    cut = run.base.group(e, f"p{p}_cut")
    diag = run.base.group(d, f"p{p}")
    fit = verify_train(t, p)
    w, r, b = run.base.heads(t, plan)
    h, g = full["h"][:, 0], full["g"][:, 0]
    first = error(diag["first"], h)
    late = error(diag["late"], g)
    a = amplitudes(h, w, r)
    s = unit(g.astype(float)) @ b
    for field in cut.values():
        identical(field[:, 4], field[:, 6])
        identical(field[:, 1], field[:, 5])
    width = e["width"]
    costs = np.broadcast_to(width[:, None] * (51 - stop), y.shape)
    reference = (cut["final"][:, 6] > 0) == y
    arms = {}
    sens = {}
    for j, arm in enumerate(run.ARMS):
        slot = (1, 2, 3, 4, 0, 2)[j] if j < 6 else 0
        identical(h, full["h"][:, slot])
        identical(h, cut["h"][:, j])
        identical(full["g"][:, slot], cut["g"][:, j])
        close(a, cut["amp"][:, j])
        z = full["g"][:, slot].astype(float)
        v = data["v"][1]
        tail = full["end"][:, slot].astype(float)
        q, fallback = control(arm, z, a, v, b, data, tail.copy())
        score = cut["score"][:, j]
        close(q, score)
        if j < 3:
            sens[arm] = inspect_direction(a, diag["J"], data["v"][j], s, score)
        keep = abs(score) < run.THRESHOLD
        identical(keep, cut["keep"][:, j])
        calls = cut["calls"][:, j]
        identical(
            calls, np.where(np.arange(52)[None, :] <= stop, 8, keep.sum(1)[:, None])
        )
        actual = cut["final"][:, j]
        raw = cut["tail"][:, j]
        if np.any(raw[~keep]):
            raise ArithmeticError("Unexpected tail")
        close(actual, np.where(keep, raw + (fallback - tail), score))
        miss = int(((actual[keep] > 0) != (fallback[keep] > 0)).sum())
        raw_miss = int(((raw[keep] > 0) != (tail[keep] > 0)).sum())
        err = max(error(raw[keep], tail[keep]), error(actual[keep], fallback[keep]))
        result = tally(y, actual, keep, calls, width, stop, reference)
        result.update(
            maxError=err,
            rawSignErrors=raw_miss,
            signErrors=miss,
            valid=(err <= run.TOL[name] and miss == 0 and raw_miss == 0),
        )
        if arm in run.DIRECT:
            result["frontier"] = frontier(
                score,
                fallback > 0,
                y,
                costs,
                arms["signed"]["hits"],
                arms["signed"]["weighted"],
            )
        arms[arm] = result
    target = arms["signed"]
    fixed = all(
        target["hits"] > arms[k]["hits"]
        and target["weighted"] < arms[k]["weighted"]
        and target["layerRows"] < arms[k]["layerRows"]
        for k in ("answer", *run.DIRECT)
    )
    valid = (
        all(x["valid"] for x in arms.values())
        and max(first, late, fit["firstError"], fit["lateError"]) <= run.TOL[name]
    )
    beats_reverse = target["hits"] > arms["reverse"]["hits"]
    counter = [k for k in run.DIRECT if arms[k]["frontier"]["reachable"]]
    return {
        "plan": list(plan),
        "training": fit,
        "directions": sens,
        "firstError": first,
        "lateError": late,
        "arms": arms,
        "valid": valid,
        "beatsFixed": fixed,
        "beatsReverse": beats_reverse,
        "counter": counter,
        "passed": valid and fixed and beats_reverse and not counter,
    }


def check(t, e, d, name, train=run.TRAIN, test=run.TEST):
    if not all(np.isfinite(a).all() for obj in (t, e, d) for a in obj.values()):
        raise ValueError("Nonfinite archive")
    if set(train) & set(test):
        raise ValueError("Seed overlap")
    dtype = getattr(torch, name)

    def labels(seeds):
        return np.stack(
            [run.base.answer(*x) for x in run.base.examples(dtype, seeds)[-1]]
        )

    y = labels(train)
    identical(y, t["labels"])
    truth = labels(test)
    identical(e["width"], np.array([16 + 4 * (s % 4) for s in test], np.int64))
    sign = np.where(y, 1.0, -1.0)
    for j in range(len(run.SITE)):
        x = unit(t["states"][:, j].astype(float))
        a, b = x[:, ::2], x[:, 1::2]
        close(t["answer"][j], primal(x, sign))
        close(
            t["relation"][j],
            primal(np.dstack((abs(a - b), a * b)), sign[:, ::2] * sign[:, 1::2]),
        )
    return [audit_plan(t, e, d, p, truth, name) for p in range(len(run.PLANS))]


def audit(folder, seals):
    if len(seals) != 3:
        raise ValueError("Three original manifests required")
    run.verify(folder, seals)
    torch.set_num_threads(1)
    archives = [
        io.load(folder / (stage + ".json"), seal)
        for stage, seal in zip(run.STAGES, seals, strict=True)
    ]
    report = {"registration": run.REG, "seals": list(seals)}
    for name in run.TOL:
        report[name] = check(*(run.base.group(x, name) for x in archives), name)
    report["passed"] = all(report[name][0]["passed"] for name in run.TOL)
    return report


if __name__ == "__main__":
    print(
        json.dumps(
            audit(Path(sys.argv[1]), sys.argv[2:]), sort_keys=True, allow_nan=False
        )
    )
