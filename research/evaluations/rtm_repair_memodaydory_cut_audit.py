"""Post-seal checks of actual suffix calls, training transport and decisions."""

import json
import sys
from pathlib import Path

import numpy as np
import rtm_repair_memodaydory_cut_run as run
import torch
from rtm_repair_memodaydory_cut_frontier import frontier
from rtm_repair_memodaydory_site_audit import identical, primal, unit


def verify_training(t, truth):
    identical(t["labels"], truth)
    labels = np.where(truth, 1.0, -1.0)
    agree = labels[:, ::2] * labels[:, 1::2]
    for j in range(len(run.SITES)):
        x = unit(t["states"][:, j].astype(float))
        a, b = x[:, ::2], x[:, 1::2]
        phi = np.dstack((abs(a - b), a * b))
        np.testing.assert_allclose(
            t["answer"][j], primal(x, labels), atol=1e-11, rtol=0
        )
        np.testing.assert_allclose(
            t["relation"][j], primal(phi, agree), atol=1e-11, rtol=0
        )
    for p, plan in enumerate(run.PLANS):
        j, k = map(run.SITES.index, plan)
        heads = run.heads(t, plan)
        amp = amplitudes(t["states"][:, j], *heads[:2]).reshape(-1, 1)
        delta = (
            unit(t[f"moved{p}"].astype(float)) - unit(t["states"][:, k].astype(float))
        ) @ heads[2]
        end = t[f"tail{p}"].astype(float) - t["end"]
        y = np.stack([delta.ravel(), end.ravel()], axis=1)
        fitted = np.linalg.lstsq(amp, y, rcond=None)[0][0]
        np.testing.assert_allclose(fitted, t[f"slopes{p}"], atol=1e-11, rtol=1e-11)


def amplitudes(h, w, r):
    x = h.astype(float)
    u = unit(x)
    a = u @ w
    left, right = u[:, ::2], u[:, 1::2]
    q = (np.dstack((abs(left - right), left * right)) @ r).clip(-1, 1)
    length = np.linalg.norm(x, axis=-1)
    out = np.zeros_like(a)
    for i, batch in enumerate(a):
        for j in range(8):
            other = j ^ 1
            if abs(batch[j]) < abs(batch[other]):
                out[i, j] = (
                    0.05
                    * min(length[i, j], length[i, other])
                    * q[i, j // 2]
                    * np.sign(batch[other])
                )
    return out


def tally(y, actual, mask, calls, width, stop, ref):
    after = calls[:, stop + 1 :]
    right = (actual > 0) == y
    return {
        "hits": int(right.sum()),
        "perGroup": right.sum(1).tolist(),
        "pending": int(mask.sum()),
        "earlyHits": int((~mask & right).sum()),
        "correctedVsBase": int((right & ~ref).sum()),
        "lostVsBase": int((~right & ref).sum()),
        "layerRows": int(after.sum()),
        "byLayer": after.sum(0).tolist(),
        "weighted": int((after * width[:, None]).sum()),
        "tailBatches": int(mask.any(1).sum()),
    }


def audit_plan(t, e, p, y, name):
    plan = run.PLANS[p]
    stop = plan[1]
    width = e["width"]
    w, r, b = run.heads(t, plan)
    slopes = t[f"slopes{p}"]
    full = {k.split("_", 2)[2]: v for k, v in e.items() if k.startswith(f"{p}_full_")}
    cut = {k.split("_", 2)[2]: v for k, v in e.items() if k.startswith(f"{p}_cut_")}
    direction = unit(w)
    h = full["h"][:, 0]
    a = amplitudes(h, w, r)
    for k in (1, 2):
        identical(h, full["h"][:, k])
    for field in cut.values():
        identical(field[:, 0], field[:, 7])
        identical(field[:, 1], field[:, 6])
    baseline = (cut["final"][:, 1] > 0) == y
    stats = {}
    for j, arm in enumerate(run.ARMS):
        slot = (1, 0, 0, 0, 0, 2, 0, 1)[j]
        identical(h, cut["h"][:, j])
        identical(full["g"][:, slot], cut["g"][:, j])
        np.testing.assert_allclose(a, cut["amp"][:, j], atol=1e-12, rtol=1e-12)
        z = full["g"][:, slot].astype(float)
        early = unit(z) @ b
        fallback = full["end"][:, slot].astype(float)
        if arm == "projected":
            early = unit(z + a[..., None] * direction) @ b
        if arm == "tangent":
            parallel = unit(z) @ direction
            grad = (direction @ b - parallel * early) / np.linalg.norm(z, axis=2)
            early += a * grad
        if arm == "fit":
            early += slopes[0] * a
            fallback += slopes[1] * a
        s = cut["score"][:, j]
        np.testing.assert_allclose(s, early, atol=1e-11, rtol=1e-11)
        keep = abs(s) < run.THRESHOLD
        identical(keep, cut["keep"][:, j])
        calls = cut["calls"][:, j]
        expected = np.where(
            np.arange(52)[None, :] <= stop, 8, keep.sum(axis=1)[:, None]
        )
        identical(calls, expected)
        tail = cut["tail"][:, j]
        if np.any(tail[~keep] != 0):
            raise ArithmeticError("Spurious fallback score")
        ref = full["end"][:, slot].astype(float)
        actual = cut["final"][:, j]
        correct = np.where(
            keep, tail + (cut["amp"][:, j] * slopes[1] if arm == "fit" else 0.0), s
        )
        np.testing.assert_array_equal(actual, correct)
        relative = np.abs(tail - ref) / (1 + np.abs(ref))
        err = relative[keep].max(initial=0.0)
        mismatch = int(((tail[keep] > 0) != (ref[keep] > 0)).sum())
        adjusted = int(((actual[keep] > 0) != (fallback[keep] > 0)).sum())
        info = tally(y, actual, keep, calls, width, stop, baseline)
        info.update(
            maxRelativeError=float(err),
            signFailures=mismatch,
            adjustedSignFailures=adjusted,
            intact=bool(err <= run.TOL[name] and mismatch == 0 and adjusted == 0),
            addedExitsVsBase=int((~keep & cut["keep"][:, 1]).sum()),
            lostExitsVsBase=int((keep & ~cut["keep"][:, 1]).sum()),
        )
        if j in (1, 2, 3, 4):
            goal = stats["write"]
            costs = np.broadcast_to(width[:, None] * (51 - stop), y.shape)
            info["frontier"] = frontier(
                s, fallback > 0, y, costs, goal["hits"], goal["weighted"]
            )
        stats[arm] = info
    main = stats["write"]
    direct = [stats[k] for k in run.ARMS[1:5]]
    valid = all(v["intact"] for v in stats.values())
    beats = all(
        main["hits"] > v["hits"]
        and main["weighted"] < v["weighted"]
        and main["layerRows"] < v["layerRows"]
        for v in direct
    )
    barrier = any(v["frontier"]["reachable"] for v in direct)
    reverse = main["hits"] > stats["reverse"]["hits"]
    return {
        "plan": list(plan),
        "arms": stats,
        "intact": valid,
        "beatsFixed": beats,
        "beatsReverse": reverse,
        "matchedAtSomeThreshold": barrier,
        "passed": valid and beats and reverse and not barrier,
        "slopes": slopes.tolist(),
        "writes": int(np.count_nonzero(a)),
        "denseHits": ((full["end"] > 0) == y[:, None, :]).sum(axis=(0, 2)).tolist(),
    }


def audit_group(t, e, name, train_seeds=run.TRAIN, eval_seeds=run.EVAL):
    for obj in (t, e):
        if not all(np.isfinite(v).all() for v in obj.values()):
            raise ValueError("Non-finite archive")
    dtype = getattr(torch, name)

    def labels(seeds):
        examples = run.examples(dtype, seeds)[-1]
        return np.stack([run.answer(*x) for x in examples]), np.array(
            [x[0].shape[1] for x in examples], np.int64
        )

    verify_training(t, labels(train_seeds)[0])
    y, width = labels(eval_seeds)
    identical(e["width"], width)
    return [audit_plan(t, e, p, y, name) for p in range(len(run.PLANS))]


def audit(folder, training, seal):
    torch.set_num_threads(1)
    t = run.load(folder, training)
    e = run.load(folder, seal, training)
    report = {"training": training, "seal": seal, "registration": run.REG}
    for name in run.TOL:
        report[name] = audit_group(run.group(t, name), run.group(e, name), name)
    report["passed"] = all(report[name][0]["passed"] for name in run.TOL)
    return report


if __name__ == "__main__":
    print(
        json.dumps(
            audit(Path(sys.argv[1]), *sys.argv[2:]), sort_keys=True, allow_nan=False
        )
    )
