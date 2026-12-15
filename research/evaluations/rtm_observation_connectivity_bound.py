"""Preserve the identity of shared observation vertices under field renaming."""

import argparse
from collections import defaultdict
import gzip
from itertools import permutations
import json
from pathlib import Path

import numpy as np

from rtm_field_alias_bound import Bucket, report, trial_layouts
from rtm_six_field_acquisition import FIELDS, PANELS, TRUTH, WEIGHTS, allowed, direct_predict, distribution

RUN = 573
NPOINTS = 1 << FIELDS
RENAMINGS = np.array([[sum(((point >> old) & 1) << new for new, old in enumerate(order))
                       for point in range(NPOINTS)] for order in permutations(range(FIELDS))], dtype=np.int64)


def canonical(support, outcomes, query):
    if len(support) != len(outcomes) or len(outcomes) > 9:
        raise ValueError("Expected at most nine aligned observations for the six-field connectivity proof.")
    relative = np.array(support, dtype=np.int64) ^ query
    values = np.sort(2 * RENAMINGS[:, relative] + np.array(outcomes, dtype=np.int64), axis=1)
    factors = 128 ** np.arange(len(outcomes), dtype=np.int64)[::-1]
    packed = values @ factors
    return len(outcomes), int(packed.min())


def enumerate_panel(weights):
    groups = defaultdict(Bucket)
    for support, queries in trial_layouts():
        outcomes, assignment = np.unique(TRUTH[:, support], axis=0, return_inverse=True)
        for label, vector in enumerate(outcomes):
            selected = assignment == label
            prior = weights[selected]
            mass = float(prior.sum())
            if not mass:
                continue
            values = prior @ TRUTH[selected][:, queries] / mass
            observed = tuple(int(value) for value in vector)
            for query, probability in zip(queries, values, strict=True):
                key = canonical(support, observed, query)
                groups[key].observe(float(probability), mass, {"points": support, "query": query, "outcomes": observed})
    result = report(groups)
    assert result["aliasedRepresentations"] == 0 and result["unavoidableBrierGap"] <= 1e-10
    return result


def recover(rows, method):
    data = [(entry["point"], entry["rejected"]) for entry in rows["initial"]]
    for stage in rows["stages"]:
        point = stage["steps"][method]
        selected, = (execution for execution in stage["executions"] if execution["point"] == point)
        data.append((point, selected["rejected"]))
    return data


def check_receipts(archive):
    with gzip.open(archive, "rt", encoding="utf-8") as handle:
        document = json.load(handle)
    reports = {}
    for method, key in (("relation", "correction"), ("field", "fieldCorrection")):
        checked = 0
        for row in document["rows"]:
            if key not in row:
                continue
            data = recover(row, method)
            receipt = row[key]
            assert data[-1] == (receipt["point"], receipt["rejected"])
            points, outcomes = zip(*data, strict=True)
            changed = (*outcomes[:-1], outcomes[-1] ^ 1)
            restored = (*outcomes[:-1], receipt["rejected"])
            prior = distribution(WEIGHTS[PANELS.index(row["panel"])])
            original = direct_predict(allowed(prior, tuple(zip(points, outcomes, strict=True))), row["queries"])
            replay = direct_predict(allowed(prior, tuple(zip(points, restored, strict=True))), row["queries"])
            assert original == replay
            for query in row["queries"]:
                signature = canonical(points, outcomes, query)
                assert signature == canonical(points, restored, query)
                assert signature != canonical(points, changed, query)
                renamed = tuple(int(RENAMINGS[153, point]) ^ 39 for point in points)
                assert signature == canonical(renamed, outcomes, int(RENAMINGS[153, query]) ^ 39)
                checked += 1
        if checked:
            reports[method] = {"restoredQueries": checked}
    return {"source": document["release"], "run": document["run"], "replayed": reports}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, action="append", required=True)
    paths = parser.parse_args().archive
    panels = {name: enumerate_panel(distribution(weights)) for name, weights in zip(PANELS, WEIGHTS, strict=True)}
    print(json.dumps({"run": RUN, "panels": panels, "nativeRecovery": [check_receipts(path) for path in paths]},
                     indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
