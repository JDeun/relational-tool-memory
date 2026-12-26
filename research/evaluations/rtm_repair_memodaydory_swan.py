"""SWAN. Check corrections via copy IDs against fresh WREN fits."""

import json
import sys
from copy import deepcopy
from pathlib import Path

import rtm_repair_memodaydory_wren as w

FIELDS = {"U": 8, "T": 3}


def source_ids(rows):
    """Select first, middle, last in each condition before any corrections."""
    groups = {key: [] for key in w.CONTROLS}
    for i, row in enumerate(rows):
        groups[tuple(row[:4])].append(i)
    if any(len(group) != 384 for group in groups.values()):
        raise ValueError("Expected 384 independent control events per condition")
    return [group[j] for group in groups.values() for j in (0, 192, 383)]


class Archive:
    def __init__(self, sources, models):
        self.rows = deepcopy(sources)
        self.models = deepcopy(models)
        self.copies = {}

    def link(self, copy_id, seed, index):
        # Register only an alias. The independent D in the source stays intact.
        if self.copies.setdefault(copy_id, (seed, index)) != (seed, index):
            raise ValueError("Copy ID already refers to another source")

    def read_d(self, copy_id):
        seed, index = self.copies[copy_id]
        return self.rows[seed][index][FIELDS["U"]]

    def correct(self, copy_id, field, value):
        seed, index = self.copies[copy_id]
        row = self.rows[seed][index]
        model = self.models[seed]
        column = FIELDS[field]
        if value not in (-1, 1):
            raise ValueError("Expected a sign")
        # T may move all eight readings to another control condition.
        for delta in (-1, 1):
            if delta == 1:
                row[column] = value
            bucket = w.INDEX[tuple(row[:4])]
            model["counts"][bucket] += delta
            for port, sign in enumerate(row[4:]):
                model["sums"][bucket][port] += delta * sign
        model["ports"] = w.infer(model["counts"], model["sums"])


def check_field(sources, models, seed, indices, field):
    archive = Archive(sources, models)
    for i in indices:
        for alias in (0, 1):
            archive.link((seed, i, alias), seed, i)
    assert archive.models == models and archive.rows == sources

    expected = deepcopy(sources[seed])
    column = FIELDS[field]
    checks = 0
    for phase, order, alias in (
        ("edit", indices, 0),
        ("undo", reversed(indices), 1),
        ("redo", indices, 1),
    ):
        for i in order:
            expected[i][column] *= -1
            archive.correct((seed, i, alias), field, expected[i][column])
            # Rebuild from the intended edits, independent of alias lookup.
            reference = w.fit({"seed": seed, "rows": expected})
            assert archive.rows[seed] == expected
            model = archive.models[seed]
            assert model == reference
            assert list(map(w.reliability, model["ports"])) == list(
                map(w.reliability, reference["ports"])
            )
            assert sum(reference["counts"]) == len(expected)
            for other in sources.keys() - {seed}:
                assert archive.rows[other] == sources[other]
                assert archive.models[other] == models[other]
            for index in indices:
                for copy in (0, 1):
                    assert (
                        archive.read_d((seed, index, copy))
                        == expected[index][FIELDS["U"]]
                    )
            checks += 1
        if phase == "edit":
            edited = deepcopy(archive.models[seed])
        elif phase == "undo":
            assert archive.rows == sources and archive.models == models
        else:
            assert archive.models[seed] == edited
    return {"copy_ids": len(archive.copies), "full_fit_checks": checks}


def audit(ibis, wren):
    sources = {device["seed"]: device["rows"] for device in ibis}
    models = {device["seed"]: device for device in wren}
    assert len(ibis) == len(wren) == len(sources) == len(models) == 3
    assert sources.keys() == models.keys()
    for device in ibis:
        assert w.fit(device) == models[device["seed"]]
    result = []
    for seed in sorted(sources):
        indices = source_ids(sources[seed])
        result.append(
            {
                "seed": seed,
                "source_indices": indices,
                "checks": {
                    field: check_field(sources, models, seed, indices, field)
                    for field in FIELDS
                },
            }
        )
    return result


if __name__ == "__main__":
    ibis, wren = (
        json.loads(Path(path).read_text(encoding="utf-8")) for path in sys.argv[1:]
    )
    print(json.dumps(audit(ibis, wren), sort_keys=True, indent=2))
