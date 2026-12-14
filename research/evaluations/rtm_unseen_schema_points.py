"""Test conservative prediction at new measured inputs without expanding tool authority."""

import argparse
from contextlib import closing
from itertools import combinations, product
import json
from pathlib import Path
from random import Random
import sqlite3
from time import monotonic

from rtm_model.discovery import CONNECTIVES, Condition, Evidence
from rtm_model.qwen import PersistentRTM
from rtm_unlogged_conditions import brier, run


def joint_masks(grid, queries, *, compound=False):
    """Keep distinct behaviors on grid and queries, including aliases on the grid alone."""
    together = (*grid, *queries)
    fields = sorted(grid[0])
    full = (1 << len(together))-1
    masks = {0: None, full: None}

    def evaluate(condition):
        mask = sum(1 << i for i, row in enumerate(together) if condition.holds(row))
        masks.setdefault(mask, None)
        masks.setdefault(mask ^ full, None)

    for field in fields:
        for threshold in sorted({row[field] for row in grid}):
            evaluate(Condition(field, "<", threshold))
            evaluate(Condition(field, "=", threshold))
    for left, right in combinations(fields, 2):
        evaluate(Condition(left, "<", right))
        evaluate(Condition(right, "<", left))
        evaluate(Condition(left, "=", right))
    if compound:
        atoms = tuple(masks)
        for first, second in combinations(atoms, 2):
            for connective in CONNECTIVES.values():
                masks.setdefault(connective(first, second), None)
    return tuple(masks)


def representatives(masks, count):
    visible = (1 << count)-1
    first = {}
    for mask in masks:
        first.setdefault(mask & visible, mask)
    return tuple(first.values())


def predicted(masks, evidence, grid_count, query_count, decoder):
    labels = {observation.rejected for _, observation in evidence}
    if labels != {0, 1} or not any(observation.kind == "intervention" for _, observation in evidence):
        return [None]*query_count
    yes = no = 0
    for _, item in evidence:
        if item.rejected:
            yes |= 1 << item.point
        else:
            no |= 1 << item.point
    consistent = [mask >> grid_count for mask in masks if mask & yes == yes and not mask & no]
    if not consistent:
        return [None]*query_count
    some, all_ = 0, (1 << query_count)-1
    for mask in consistent:
        some |= mask
        all_ &= mask
    results = []
    for offset in range(query_count):
        bit = 1 << offset
        results.append(decoder[1] if all_ & bit else None if some & bit else decoder[0])
    return results


def world(index, decoder):
    alias, compound, inclusive = index >= 12, index % 3 == 2, index % 2 == 0
    rng = Random(f"rtm/293/{index}")
    size_key, quota_key, active_key, proxy_key = (f"channel-{rng.randrange(2**42):011x}" for _ in range(4))
    points = list(product(range(4), range(4), range(2)))
    if compound and not alias:
        def held_combination(point):
            size, quota, _ = point
            return size != quota and quota != 2 and (size+quota) % 3 == 0

        queries = [(*point, None) for point in points if held_combination(point)]
        points = [point for point in points if not held_combination(point)]
    elif alias:
        queries = [(size, quota, 1, 2*size-quota) for size in range(5, 9) for quota in (size-1, size+1)]
    else:
        queries = [(*point, None) for point in product(range(4, 8), range(4, 8), range(2))]
    rng.shuffle(points)
    rng.shuffle(queries)

    def measured(point):
        size, quota, active, proxy = point
        row = {size_key: size, quota_key: quota, active_key: active}
        if alias:
            row[proxy_key] = proxy
        return row

    grid = [measured((*point, point[1])) for point in points]
    unknowns = [measured(point) for point in queries]
    relation = "length(value) <= quota" if inclusive else "length(value) < quota"
    rule = f"(enabled = 0 OR {relation})" if compound else relation
    with closing(sqlite3.connect(":memory:")) as tool:
        tool.execute(f"CREATE TABLE request(value BLOB, quota INTEGER, enabled INTEGER, CHECK({rule}))")

        def actual(point):
            size, quota, active = point[:3]
            try:
                tool.execute("INSERT INTO request VALUES (?, ?, ?)", (bytes(size), quota, active))
            except sqlite3.IntegrityError:
                return 1
            return 0

        original = {i: actual(point) for i, point in enumerate(points)
                    if point[0] != 2 and point[1] == 2 and point[2] == 1}
        memory, used, _ = run(grid, original, lambda i: actual(points[i]), compound=compound, budget=12)
        assert len(memory.evidence) > len(original)
        pool = joint_masks(grid, unknowns, compound=compound)
        at = (len(grid), len(queries), decoder)
        guesses = predicted(pool, memory.evidence, *at)
        compressed = predicted(representatives(pool, len(grid)), memory.evidence, *at)
        labels = [actual(point) for point in queries]

    identity, known = memory.evidence[0]
    memory.observe("contradiction-control", Evidence(known.point, 1-known.rejected))
    assert memory.evidence[0][0] == identity and predicted(pool, memory.evidence, *at) == [None]*len(queries)
    memory.retract("contradiction-control")
    assert predicted(pool, memory.evidence, *at) == guesses
    losing = sum(p is not None and int(p >= .5) != y for p, y in zip(guesses, labels, strict=True))
    naive_losing = sum(p is not None and int(p >= .5) != y for p, y in zip(compressed, labels, strict=True))
    return {"index": index, "world": "alias" if alias else "generalization", "compound": compound,
            "approved_points": len(grid), "interventions": len(used)-len(original), "paired_behaviors": len(pool),
            "candidate": brier(guesses, labels), "representative": brier(compressed, labels),
            "candidate_wrong": losing, "representative_wrong": naive_losing, "exact_contradiction_recovery": True}


def aggregate(rows, arm):
    count = sum(row[arm]["queries"] for row in rows)
    covered = sum(row[arm]["covered"] for row in rows)
    score = sum(row[arm]["brier"]*row[arm]["queries"] for row in rows)/count
    return {"queries": count, "predicted": covered, "coverage": covered/count, "brier": score,
            "wrong": sum(row[f"{arm}_wrong"] for row in rows)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    args = parser.parse_args()
    started = monotonic()
    model = PersistentRTM.load(args.checkpoint, args.weights, scope="heldout-numeric-alias-293", warmup=False)
    decoder = model.decode_schema_outcomes()
    assert 0 <= decoder[0] < .5 < decoder[1] <= 1
    rows = [world(index, decoder) for index in range(24)]
    generalization, alias = rows[:12], rows[12:]
    positive, negative = (aggregate(worlds, "candidate") for worlds in (generalization, alias))
    overall = aggregate(rows, "candidate")
    kept = positive["coverage"] >= .5 and positive["wrong"] == 0 and negative["predicted"] == 0 and overall["brier"] <= .21
    print(json.dumps({"run": 294, "decision": "fresh-holdout-candidate" if kept else "discard", "qwen_decoder": decoder,
                      "seconds": monotonic()-started, "candidate": {"generalization": positive, "ambiguous": negative,
                      "overall": overall}, "first_representative": aggregate(rows, "representative"),
                      "current_grid_only_off_grid_brier": .25, "approved_customer_cases": 0, "worlds": rows}, indent=2))


if __name__ == "__main__":
    main()
