"""MACADAMIA. Audit one historical response correction at a time, before calibration."""

import json
import sys
from math import lcm
from pathlib import Path
from typing import NamedTuple

import rtm_repair_memodaydory_almond as a
import rtm_repair_memodaydory_chestnut as chestnut

BITS = ("role", "bias", "wire")
BRANCHES = ("stop", "normal_neg", "normal_pos", "reverse_neg", "reverse_pos")


class Record(NamedTuple):
    rows: tuple
    weights: tuple
    modes: tuple
    map_device: tuple
    policy: tuple


def record(rows, weights):
    total = sum(weights)
    modes = tuple(
        int(2 * sum(w for w, h in zip(weights, a.HYPS, strict=True) if h[k]) > total)
        for k in range(3)
    )
    best = a.HYPS[weights.index(max(weights))]
    policy = tuple(tuple(a.answer(weights, history)[0]) for history in a.HIST)
    return Record(rows, weights, modes, best, policy)


def replay(rows):
    return record(rows, chestnut.archive(rows))


def toggle(table, key, index):
    """Replace D with -D by multiplying each mass by (32-L)/L."""
    rows, weights, *_ = table[key]
    x, y, e, s, d = rows[index]
    positive = a.likelihood((x, y, e, s))
    observed = positive if d == 1 else tuple(32 - p for p in positive)
    # The archived masses have already been reduced, so L need not divide w.
    common = lcm(*observed)
    updated = chestnut.reduce_weights(
        [w * (32 - p) * (common // p) for w, p in zip(weights, observed, strict=True)]
    )
    changed = rows[:index] + ((x, y, e, s, -d),) + rows[index + 1 :]
    table[key] = record(changed, updated)


def audit(original, key, index):
    """Independently replay the modified history, then test all three transitions."""
    before = original[key]
    rows = list(before.rows)
    row = rows[index]
    rows[index] = (*row[:-1], -row[-1])
    corrected = replay(tuple(rows))
    expected = original | {key: corrected}
    # Records and their fields are immutable. Each edit starts from the same archive.
    live = original.copy()
    for stage, target in (
        ("correction", expected),
        ("undo", original),
        ("reapply", expected),
    ):
        toggle(live, key, index)
        if live != target:
            raise ArithmeticError(f"{stage} mismatch at bundle {key}, row {index}")
    return live[key]


def changes(before, after):
    modes = [
        name
        for name, old, new in zip(BITS, before.modes, after.modes, strict=True)
        if old != new
    ]
    if before.map_device != after.map_device:
        modes.append("map")
    actions = []
    answers = []
    for i, (old, new) in enumerate(zip(before.policy, after.policy, strict=True)):
        if old[0] != new[0]:
            actions.append(i)
        for branch, prev, curr in zip(BRANCHES, old[1:], new[1:], strict=True):
            if prev != curr:
                answers.append((i, branch))
    return modes, actions, answers


def report(records):
    original = {}
    for item in records:
        key = item["id"]
        if key in original:
            raise ValueError("duplicate bundle id")
        original[key] = replay(tuple(map(tuple, item["rows"])))

    edits = 0
    changed = []
    kinds = ("action", "answer", "decision")
    edit_counts = dict.fromkeys((*BITS, "map", *kinds), 0)
    histories = dict.fromkeys(kinds, 0)
    branches = dict.fromkeys(BRANCHES, 0)
    for key, before in sorted(original.items()):
        for index in range(len(before.rows)):
            after = audit(original, key, index)
            edits += 1
            modes, actions, answers = changes(before, after)
            if not (modes or actions or answers):
                continue
            changed.append(
                {
                    "id": key,
                    "row": index,
                    "modes": modes,
                    "actions": actions,
                    "answers": answers,
                }
            )
            for mode in modes:
                edit_counts[mode] += 1
            for _, branch in answers:
                branches[branch] += 1
            answer_rows = {i for i, _ in answers}
            for kind, rows in (
                ("action", actions),
                ("answer", answer_rows),
                ("decision", answer_rows.union(actions)),
            ):
                edit_counts[kind] += bool(rows)
                histories[kind] += len(rows)

    return {
        "edits": edits,
        "checks": {
            "correction": edits,
            "undo": edits,
            "reapply": edits,
            "unrelated": 3 * edits * (len(original) - 1),
        },
        "changed_edits": edit_counts,
        "changed_histories": histories,
        "changed_branches": branches,
        "changed": changed,
    }


if __name__ == "__main__":
    source = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    print(json.dumps(report(source), sort_keys=True))
