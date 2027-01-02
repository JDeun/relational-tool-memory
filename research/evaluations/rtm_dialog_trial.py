"""Use observations from actual sessions in the order specified by each policy."""

import json
import random
import sys
from collections import Counter
from pathlib import Path

import rtm_dialog_policy as policy
import rtm_dialog_records as records
from rtm_dialog_learn import train_beliefs

SEEDS = {"train": 511101001, "A": 511101002, "B": 511101003}


def order(tag, n):
    ids = list(range(n))
    random.Random(SEEDS[tag]).shuffle(ids)
    return ids


def observations(panel, idx):
    return {
        "first": [[a[k] for k in idx] for a in panel["first"]],
        "second": [[[b[k] for k in idx] for b in menu] for menu in panel["second"]],
    }


def beliefs(train, panel, tag):
    idx = order("train", len(train["labels"]))
    counts = [[train["weights"][a][b] for b in idx] for a in idx]
    n = len(panel["labels"])
    test = order(tag, n)
    estimates, checks = train_beliefs(
        observations(train, idx), counts, observations(panel, test)
    )
    positions = [test.index(i) for i in range(n)]
    return {
        name: [[rows[i][j] for j in positions] for i in positions]
        for name, rows in estimates.items()
    }, checks


def exercise(design, labels, events):
    """Independent edit of each stream having a viable competing explanation."""
    ledger = policy.Ledger(design)
    for w, (left, right) in enumerate(events):
        ledger.put(w, left, right)
    totals = Counter(
        {"edits": 0, "recovered": 0, "lost": 0, "changed": 0, "restored": 0}
    )
    for w, (left, right) in enumerate(events):
        branch = design.branches[left]
        previous = next((b for b in branch.leaves if b != right), None)
        if previous is None:
            continue
        other = (w + 1) % len(events)
        anchor = ledger.read(other)
        correct = ledger.read(w)
        assert ledger.edit(w, previous) == right
        wrong = ledger.read(w)
        assert wrong != correct and ledger.read(other) == anchor
        assert ledger.edit(w, right) == previous and ledger.read(w) == correct
        assert ledger.edit(w, previous) == right and ledger.read(w) == wrong
        assert ledger.edit(w, right) == previous and ledger.read(w) == correct
        assert ledger.read(other) == anchor
        before = labels[wrong[2].answer]
        after = labels[correct[2].answer]
        totals.update(
            edits=1,
            changed=int(before != after),
            restored=1,
            recovered=int(before != labels[w] and after == labels[w]),
            lost=int(before == labels[w] and after != labels[w]),
        )
    return totals


def count(rows, labels, weights):
    n = len(labels)
    metrics = dict.fromkeys(["first", "second", "both", "fixed", "lost", "rejected"], 0)
    for index, (_, _, mask, pred) in enumerate(rows):
        old, now = divmod(index, n)
        expected = labels[now]
        answer = labels[pred]
        mass = weights[old][now]
        metrics["first"] += mass * (answer[0] == expected[0])
        metrics["second"] += mass * (answer[1] == expected[1])
        metrics["both"] += mass * (answer == expected)
        metrics["fixed"] += mass * (labels[old] != expected == answer)
        metrics["lost"] += mass * (labels[old] == expected != answer)
        metrics["rejected"] += mass * ((mask >> old) & 1 == 0)
    return metrics


def run_policy(tag, book, priors, rule):
    rows = []
    repairs = Counter()
    n = len(priors)
    tie = order(tag, n)
    for prior in priors:
        design = policy.plan(book, prior, tie, rule)
        events = []
        for now in range(n):
            row, event = policy.step(design, records.start(tag, now))
            rows.append(row)
            events.append(event)
        repairs.update(exercise(design, book["labels"], events))
    return rows, dict(repairs)


def trial(protocol, tag):
    if tag not in ("A", "B") or not __debug__:
        raise ValueError("expected A or B with verification enabled")
    panel = protocol[tag]
    book = {k: panel[k] for k in ("first", "second", "labels")}
    models, checks = beliefs(protocol["train"], book, tag)
    runs = {k: (v, "adaptive") for k, v in models.items()}
    for k in ("uniform", "stay", "linear", "quad", "pattern", "q06", "q17"):
        runs[k + "_fixed"] = (models[k], "fixed")
    for k in ("linear", "q06", "q17"):
        runs[k + "_ec"] = (models[k], "ec")
    runs["oracle"] = (panel["weights"], "adaptive")
    runs["fixed"] = (panel["weights"], "fixed")
    rows, repairs, metrics = {}, {}, {}
    for name, (values, rule) in runs.items():
        rows[name], repairs[name] = run_policy(tag, book, values, rule)
        metrics[name] = count(rows[name], book["labels"], panel["weights"])
    return {
        "tag": tag,
        "rows": rows,
        "repairs": repairs,
        "metrics": metrics,
        "checks": checks,
        "priors": models,
    }


if __name__ == "__main__":
    print(
        json.dumps(
            trial(json.loads(Path(sys.argv[1]).read_bytes()), sys.argv[2]),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    )
