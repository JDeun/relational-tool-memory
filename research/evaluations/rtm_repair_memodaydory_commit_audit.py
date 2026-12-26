"""Score SQLite predictions only after all three stages have been sealed."""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_commit_exact as exact
import rtm_repair_memodaydory_commit_metrics as metrics
import rtm_repair_memodaydory_commit_run as run
from rtm_repair_memodaydory_commit_policy import ARMS, PRICES, plan, policies


def oracle(profile):
    # Logical expectations for each individual statement and transaction.
    f, c, u = profile
    probes = (f != 1, f == 0, c, u, (f == 0) and c)
    target = (f != 1, (f == 0) and c, c, u, c and u, f == 0, (f != 1) and c, u)
    return tuple(map(int, probes)), tuple(map(int, target))


def weights(profile, case):
    def one(q):
        d = sum(x != y for x, y in zip(profile, q, strict=True))
        if case == "basic":
            return (9, 3, 1, 1)[d]
        if case == "uniform":
            return 1
        if case == "shift":
            return (1, 1, 3, 5)[d]
        raise ValueError("Unknown prior")

    return np.array([one(q) for q in run.PROFILES], np.int64)


def trace(tree, signature):
    recorded = np.full((3, 2), -1, dtype=np.int8)
    cost = 0
    seen = set()
    while tree[0] != -1:
        j = tree[0]
        if j in seen or j not in range(5) or cost + PRICES[j] > 3:
            raise ValueError("Illegal diagnostic")
        value = int(signature[j])
        recorded[len(seen)] = j, value
        cost += PRICES[j]
        seen.add(j)
        tree = tree[1 + value]
    return tree[1], recorded, cost


def replay(probes, y, records):
    """Track one historical transition by index, preserving other records."""
    trained = []
    totals = []
    revisions = []
    for old, profile in enumerate(run.PROFILES):
        w = weights(profile, "basic")
        r = list(map(int, records[old]))
        if not np.array_equal(np.bincount(r, minlength=12), w):
            raise ValueError("History changed")
        original = plan(probes, y, w)
        trained.append(policies(probes, y, w, y[old]))
        totals.append(original[1:])
        index = 12
        if r[index] != old:
            raise ValueError("Missing transition to revise")
        f, c, u = profile
        corrected = run.PROFILES.index(((f + 1) % 3, 1 - c, 1 - u))
        stages = []
        for new in (None, corrected, old):
            if r[index] is not None:
                w[r[index]] -= 1
            r[index] = new
            if new is not None:
                w[new] += 1
            counts = Counter(k for k in r if k is not None)
            recalculated = [counts[j] for j in range(12)]
            incremental = plan(probes, y, w)
            brute = exact.solve(probes, y, recalculated, "adaptive")
            if w.tolist() != recalculated or incremental != brute:
                raise ArithmeticError("Reconstructed policy mismatch")
            stages.append(
                {
                    "planChanged": incremental[0] != original[0],
                    "loss": incremental[1],
                    "units": incremental[2],
                }
            )
        if (
            original != incremental
            or not np.array_equal(w, weights(profile, "basic"))
            or r != records[old].tolist()
        ):
            raise ArithmeticError("Did not restore transitions")
        revisions.append(stages)
    return json.loads(json.dumps(trained)), totals, revisions


def check(data):
    mem, actual, ended = data
    probes = mem["probes"]
    y = run.labels(mem["targets"])
    if not all(
        np.array_equal(probes[i], oracle(t)[0])
        and np.array_equal(mem["targets"][i], oracle(t)[1])
        for i, t in enumerate(run.PROFILES)
    ):
        raise ValueError("Wrong calibration")
    plans, totals, revision = replay(probes, y, mem["records"])
    if plans != json.loads(mem["plans"].item()):
        raise ValueError("Changed committed plans")
    old, now = divmod(run.order(), 12)
    if not np.array_equal(
        np.sort(old * 12 + now), np.arange(144)
    ) or not np.array_equal(ended["targets"], mem["targets"][now]):
        raise ValueError("Target truth differs from calibration")
    pred, steps, price = actual["pred"], actual["steps"], actual["cost"]
    if (
        steps.shape != (9, 144, 3, 2)
        or pred.shape != (9, 144, 4)
        or price.shape != (9, 144)
        or any(x.dtype != np.int8 for x in (steps, pred, price))
        or not np.array_equal(steps[0], steps[1])
        or ARMS != metrics.ARMS
        or PRICES != exact.PRICES
    ):
        raise ValueError("Unexpected prediction records")
    unique = 0
    for i, (h, t) in enumerate(zip(old, now, strict=True)):
        observed = set()
        for j, tree in enumerate(plans[h]):
            bits, events, charge = trace(tree, probes[t])
            if not (
                np.array_equal(events, steps[j, i])
                and np.array_equal(pred[j, i], bits)
                and charge == price[j, i]
            ):
                raise ValueError("Incorrect conditional observation or cost")
            observed.update(k for k, v in events if k != -1)
        unique += len(observed)

    calls = (steps[:, :, :, 0] >= 0).sum(axis=2)
    results = {}
    for case in ("basic", "uniform", "shift"):
        mass = np.stack([weights(p, case) for p in run.PROFILES])[old, now]
        scores = metrics.summarize(
            pred, y[old], run.labels(ended["targets"]), price, calls, mass
        )
        for j, name in enumerate(ARMS):
            loss = 0
            charged = 0
            for i in range(144):
                penalty = sum(
                    4 if v == -1 else 16 * int(v != truth)
                    for v, truth in zip(pred[j, i], y[now[i]], strict=True)
                )
                cost = sum(PRICES[int(a)] for a, b in steps[j, i] if a >= 0)
                loss += int(mass[i]) * (cost + penalty)
                charged += int(mass[i]) * cost
            if (loss, charged) != tuple(
                scores["arms"][name]["weighted"][k] for k in ("loss", "units")
            ):
                raise ArithmeticError("Independent pricing error")
        results[case] = scores
    weighted = results["basic"]["arms"]["adaptive"]["weighted"]
    if [weighted["loss"], weighted["units"]] != np.sum(totals, axis=0).tolist():
        raise ArithmeticError("Incorrect expected training risk")
    groups = defaultdict(list)
    for i, bits in enumerate(probes):
        groups[tuple(map(int, bits[[0, 2, 3]]))].append(i)
    indistinguishable = [
        rows for rows in groups.values() if len(np.unique(y[rows], axis=0)) > 1
    ]
    return {
        "results": results,
        "changed": revision,
        "trees": {k: exact.tree_count(k) for k in ("adaptive", "fixed")},
        "immediateCollisions": indistinguishable,
        "sharedProbeExecutions": unique,
        "trialCalls": int(calls.sum()),
        "calibrationExecutions": int(probes.size + mem["targets"].size),
        "targetExecutions": int(ended["targets"].size),
        "paidCommitRows": ((steps[:, :, :, 0] == 1) | (steps[:, :, :, 0] == 4))
        .any(axis=2)
        .sum(axis=1)
        .tolist(),
        "firstAction": [trees[0][0] for trees in plans],
    }


def audit(folder, seals):
    if len(seals) != 3:
        raise ValueError("Require three commitments")
    run.verify_chain(folder, seals)
    data = [
        io.load(folder / (stage + ".json"), seal)
        for stage, seal in zip(run.STAGES, seals, strict=True)
    ]
    return {"registration": run.REG, "seals": list(seals), **check(data)}


if __name__ == "__main__":
    print(
        json.dumps(
            audit(Path(sys.argv[1]), sys.argv[2:]), sort_keys=True, allow_nan=False
        )
    )
