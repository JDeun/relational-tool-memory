"""DILL checks single-original corrections against complete CUMIN refits.

Each alias addresses an original by device and row, never by its observed
values. Aliases do not contribute observations. Correcting the real link L
leaves the noisy report M and the alias destination unchanged.
"""

import json
import sys
from copy import deepcopy
from pathlib import Path

import rtm_repair_memodaydory_cumin as cumin

FIELDS = {"U": 7, "L": 2}
PHASES = ("correct", "undo", "redo")


def select(rows, n):
    """Take one original per occupied CUMIN cell, then fill in input order."""
    if not 0 < n <= len(rows):
        raise ValueError("Need at least n distinct originals")
    first = {}
    for index, row in enumerate(rows):
        first.setdefault((*row[:4], row[7]), index)
    return list(dict.fromkeys((*first.values(), *range(len(rows)))))[:n]


def correct(devices, fits, aliases, copy_id, field, value):
    """Apply one replacement through a copy, updating just its source counts."""
    seed, index = aliases[copy_id]
    row = devices[seed]["rows"][index]
    stats = fits[seed]["stats"]
    cumin.edit(stats, row, -1)
    row[FIELDS[field]] = value
    cumin.edit(stats, row, 1)
    fits[seed].update(cumin.infer(stats))


def report(devices, fitted, *, n=32):
    sources = {d["seed"]: d for d in devices}
    baseline = {fit["seed"]: fit for fit in fitted}
    if (
        not sources
        or len(sources) != len(devices)
        or len(baseline) != len(fitted)
        or sources.keys() != baseline.keys()
    ):
        raise ValueError("Expected one device and one fit per seed")
    for seed, device in sources.items():
        if baseline[seed] != cumin.fit(device):
            raise ValueError(f"Stale input fit for {seed}")

    origins = ((seed, i) for seed, d in sources.items() for i in range(len(d["rows"])))
    original_links = dict(enumerate(origins))
    copy_ids = {origin: key for key, origin in original_links.items()}
    aliases = original_links.copy()
    live, learned = deepcopy((sources, baseline))
    results = []
    checked = 0
    for seed, device in sources.items():
        indices = select(device["rows"], n)
        counts = {field: dict.fromkeys(PHASES, 0) for field in FIELDS}
        for index in indices:
            row = device["rows"][index]
            copy_id = copy_ids[seed, index]
            for field, column in FIELDS.items():
                expected = {**device, "rows": device["rows"].copy()}
                expected["rows"][index] = row.copy()
                for phase in PHASES:
                    value = row[column] if phase == "undo" else -row[column]
                    correct(live, learned, aliases, copy_id, field, value)
                    expected["rows"][index][column] = value
                    case = (seed, index, field, phase)
                    if aliases != original_links:
                        raise AssertionError(("Alias changed", case))
                    if live != sources | {seed: expected}:
                        raise AssertionError(
                            ("Wrong original or unrelated change", case)
                        )
                    # FENNEL's fitted probabilities are deterministic functions of
                    # these integer tables and the inferred port and cause. Exact
                    # equality of all inputs implies equality of every probability.
                    if learned != baseline | {seed: cumin.fit(expected)}:
                        raise AssertionError(("Fit differs from full recount", case))
                    counts[field][phase] += 1
                    checked += 1
                # Discard this trial. Each field and original starts at baseline.
                live[seed]["rows"][index] = row.copy()
                learned[seed] = deepcopy(baseline[seed])
        results.append({"seed": seed, "indices": indices, "checks": counts})
    return {
        "alias_count": len(aliases),
        "selected_per_device": n,
        "verified_transitions": checked,
        "devices": results,
    }


if __name__ == "__main__":
    originals = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    models = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
    print(json.dumps(report(originals, models), sort_keys=True))
