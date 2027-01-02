"""R1374. Count repeated original signed instances, independently of request identity."""

from collections import defaultdict

import rtm_trust_local_inputs as data
import torch

archive = data.archive
select = archive.study.select
PAIR = select.budget.history.replay.checks.replay.pair.PAIRS


def components(rows):
    users = defaultdict(set)
    for j, row in enumerate(rows):
        assert len(row) == len(set(row)) == 2
        for k in row:
            users[k].add(j)
    shared = {k: sorted(v) for k, v in users.items() if len(v) > 1}
    groups = []
    left = set(range(len(rows)))
    while left:
        found = {min(left)}
        fringe = found.copy()
        while fringe:
            i = fringe.pop()
            for r in rows[i]:
                fringe.update(users[r] - found)
                found.update(users[r])
        groups.append(sorted(found))
        left -= found
    return {
        "unique": len(users),
        "shared": len(shared),
        "affected": len(set().union(*map(set, shared.values()))),
        "largest": max(map(len, groups)),
        "components": groups,
        "instances": rows,
        "sharedBy": shared,
    }


def recover(study, i, item):
    v = item["version"]
    rows = []
    with study.active(v):
        for number in (795, 796):
            select.provider.select_fixture(number)
            scopes = item["data"]["groups"][str(number)]
            records = {}
            for g in scopes:
                events = g["events"] + [g["donor"]]
                split, j = g["split"], g["group"]
                assert (
                    len(select.provider.calibration_masks(g["meta"], events, split, j))
                    == 2
                )
                records[split, j] = [e["instance"] for e in events]
            assert len(records) == 16
            for g in scopes:
                split, j = g["split"], g["group"]
                u, w = PAIR[(i + len(rows)) % 4]
                rows.append(
                    [
                        records[split, (j + 3 * u) % 8][0],
                        records[split, (j + 5 * w) % 8][1],
                    ]
                )
    assert len(rows) == 32
    return rows


def report():
    trials = {}
    sets = []
    for run, domain, path, digest in (
        (1324, data.blind.trial.fresh, data.blind.tx.trial.PATH, data.blind.LOCK),
        (
            1347,
            data.plan.fresh,
            data.plan.OBS,
            data.b.fresh.read(data.plan.PRED)["observations"],
        ),
    ):
        doc = data.b.fresh.read(path)
        assert data.digest(doc) == digest and len(doc["entries"]) == 8
        rows = []
        for i, item in enumerate(doc["entries"]):
            assert item["version"] == run + i
            rows.extend(recover(domain, i, item))
        record = components(rows)
        record["source"] = digest
        record["crossRegime"] = sum(
            len({i // 16 for i in g}) > 1 for g in record["components"]
        )
        trials[run] = record
        sets.append({r for row in rows for r in row})
    return {
        "run": 1374,
        "trials": trials,
        "overlap": sorted(sets[0] & sets[1]),
        "newTargets": 0,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    data.b.decoder.print_report(report())
