"""Check actual disjoint calls, rebuild all revisions and compare two planners."""

import json
import sys
from pathlib import Path

import numpy as np
import rtm_repair_memodaydory_triple_exact as exact
import rtm_repair_memodaydory_triple_run as run


def check(value, message):
    if not value:
        raise ValueError(message)


def replay(data, new):
    check(set(data) == set(new), "Different fields")
    for k, x in data.items():
        y = new[k]
        check(
            x.shape == y.shape and x.dtype == y.dtype and x.tobytes() == y.tobytes(), k
        )


def consensus(matched, labels):
    ids = np.flatnonzero(matched)
    code = sum(1 << int(i) for i in ids)
    read = np.full(labels.shape[1], -1, dtype=np.int8)
    if len(ids):
        y = labels[ids]
        known = y.min(0) == y.max(0)
        read[known] = y[0, known]
    return code, tuple(read)


def rebuild(history, probes, labels):
    matched = np.ones(len(probes), dtype=bool)
    for k, bit in history:
        matched &= probes[:, k] == bit
    return consensus(matched, labels)


def revise(history, probes, labels, original):
    errors = np.zeros(len(probes), dtype=int)
    for k, bit in history:
        errors += probes[:, k] != bit
    check(consensus(errors == 0, labels) == original, "Incorrect hypothesis mask")
    changes = [0, 0, 0]
    for pos, (k, bit) in enumerate(history):
        wrong = (probes[:, k] != bit).astype(int)
        alternate = 1 - wrong
        rest = history[:pos] + history[pos + 1 :]
        for j, (step, events) in enumerate(
            (
                (-wrong, rest),
                (alternate, rest + [(k, 1 - bit)]),
                (wrong - alternate, history),
            )
        ):
            errors += step
            local = consensus(errors == 0, labels)
            check(
                local == rebuild(events, probes, labels),
                "Revision differs from rebuild",
            )
            changes[j] += int(local[1] != original[1])
        check(local == original, "Restoration failed")
    return changes


def trace_audit(saved, tests, labels):
    n = len(run.HYPOTHESES)
    changes = np.zeros(3, dtype=int)
    count = 0
    by_state = saved["trace"]
    for i, history in enumerate(by_state):
        unique = set()
        for j, rows in enumerate(history):
            for b, log in enumerate(rows):
                length = int((log[:, 0] != -1).sum())
                check(length <= b and (log[length:] == -1).all(), "Call budget")
                events = [tuple(map(int, event)) for event in log[:length]]
                check(len({t for t, _ in events}) == length, "Repeated probe")
                for t, bit in events:
                    check(
                        0 <= t < tests.shape[1] and bit == tests[i, t],
                        "Incorrect response",
                    )
                    unique.add(t)
                original = (int(saved["mask"][i, j, b]), tuple(saved["bits"][i, j, b]))
                changes += revise(events, tests[:n], labels[:n], original)
                count += length
        check(len(unique) == saved["unique"][i], "Distinct calls")
    return {
        "references": count,
        "uniqueCalls": int(saved["unique"].sum()),
        "editChecks": 3 * count,
        "decisionChanges": changes.tolist(),
    }


def metrics(traces, masks, bits, labels):
    calls = (traces[:, :, 0] != -1).sum(1)
    answered = bits >= 0
    wrong = answered & (labels != bits)
    sizes = [int(m).bit_count() for m in masks]
    visible = [tuple(map(tuple, t)) for t in traces]
    known = int(answered.sum())
    identified = sizes.count(1)
    return {
        "states": len(bits),
        "scores": [known, identified, len(set(visible))],
        "unknown": int(bits.size - known),
        "wrong": int(wrong.sum()),
        "statesWrong": int(wrong.any(1).sum()),
        "resolvedAll": int(answered.all(1).sum()),
        "statesFullyCorrect": int((bits == labels).all(1).sum()),
        "empty": sizes.count(0),
        "totalCalls": int(calls.sum()),
        "maxCalls": int(calls.max()),
        "callsHistogram": np.bincount(calls, minlength=5).tolist(),
    }


def ambiguity(tests, labels):
    groups = {}
    for i, x in enumerate(tests):
        groups.setdefault(tuple(x), []).append(i)
    least = 0
    unresolved = 0
    different = 0
    examples = []
    for ids in groups.values():
        if len(ids) < 2:
            continue
        unresolved += len(ids)
        y = labels[ids]
        least += int(np.minimum(y.sum(0), len(ids) - y.sum(0)).sum())
        if (y != y[0]).any():
            different += len(ids)
            if len(examples) < 2:
                j = ids[int(np.flatnonzero((y != y[0]).any(1))[0])]
                examples.append(
                    {
                        "states": [run.FAULTS[ids[0]], run.FAULTS[j]],
                        "inputs": tests[j].tolist(),
                        "targets": [labels[ids[0]].tolist(), labels[j].tolist()],
                    }
                )
    return {
        "states": len(labels),
        "distinctResponses": len(groups),
        "unresolvedCauses": unresolved,
        "unresolvedRelations": different,
        "minTotalErrorsAtFullCoverage": least,
        "examples": examples,
    }


def evaluate(saved, outcomes):
    n = len(run.HYPOTHESES)
    tests = outcomes["tests"]
    labels = outcomes["pairs"][:, :, 0] ^ outcomes["pairs"][:, :, 1]
    p, y = run.assumptions()
    check((outcomes["single"] == 1).all(), "Single feature changed")
    check(
        np.array_equal(p, tests[:n]) and np.array_equal(y, labels[:n]),
        "Incorrect predicted assumptions",
    )
    verified = trace_audit(saved, tests, labels)
    scores = []
    strata = [np.arange(n), np.arange(n, n + 45), np.arange(n + 45, len(tests))]
    for b in run.BUDGETS:
        controls = exact.values(tests[:n], labels[:n], b)
        by_method = {}
        for j, method in enumerate(run.METHODS):
            rows = []
            for idx in strata:
                rows.append(
                    metrics(
                        saved["trace"][idx, j, b],
                        saved["mask"][idx, j, b],
                        saved["bits"][idx, j, b],
                        labels[idx],
                    )
                )
            check(
                rows[0]["wrong"] == 0 and rows[0]["empty"] == 0,
                "Error on supported hypothesis",
            )
            if method in controls:
                check(tuple(rows[0]["scores"]) == controls[method], "Oracle mismatch")
            by_method[method] = rows
        scores.append(by_method)
    two = scores[2]
    return {
        "revisions": verified,
        "byBudget": scores,
        "allIdentifiedInFour": scores[4]["adaptive"][0]["scores"][:2] == [n * 5, n],
        "extraAtTwo": all(
            two["adaptive"][0]["scores"][0] > two[m][0]["scores"][0]
            for m in run.METHODS[1:]
        ),
        "allTests": [ambiguity(tests[:i], labels[:i]) for i in (n, n + 45, len(tests))],
        "outsideAlwaysTrustErrors": [int(labels[s].sum()) for s in strata],
        "firstWrong": witness(saved, labels, n),
    }


def witness(saved, labels, n):
    out = []
    for i in range(n, len(labels)):
        bits = saved["bits"][i, 0, 4]
        if ((bits != labels[i]) & (bits >= 0)).any():
            out.append(
                {
                    "faults": run.FAULTS[i],
                    "trace": saved["trace"][i, 0, 4].tolist(),
                    "hypothesisSet": int(saved["mask"][i, 0, 4]),
                    "predicted": bits.tolist(),
                    "truth": labels[i].tolist(),
                }
            )
            break
    return out


def audit(folder, a, b):
    saved = run.load(folder, "choices", a)
    observations = run.load(folder, "outcomes", b, a)
    replay(saved, run.choices())
    replay(observations, run.outcomes())
    return {
        "registration": run.REG,
        "choices": a,
        "outcomes": b,
        **evaluate(saved, observations),
    }


if __name__ == "__main__":
    print(
        json.dumps(
            audit(Path(sys.argv[1]), *sys.argv[2:]), sort_keys=True, allow_nan=False
        )
    )
