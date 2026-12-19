"""R1412–1443. Hidden domain assignment for a paired transfer experiment."""

from random import Random

import numpy as np
import rtm_trust_pool as pool
import rtm_trust_shift_fresh as fresh

digest = pool.digest
trial = pool.trial
ROLES = ("calibration", "target")


def rng(*parts):
    return Random(digest(["R1412", *parts]))


def rates(v):
    # The blocked assignment and rates are available to the generator and scorer only.
    assert v in fresh.VERSIONS
    phase, offset = divmod(v - 1412, 16)
    member, pair = divmod(offset, 8)
    family = pair % 4
    source = 1381 + phase * 8 + pair
    assert trial.fresh.FAMILIES[source] == fresh.FAMILIES[v]
    magnitude = 1 if pair // 4 == rng("magnitude", phase, family).randrange(2) else 3
    past = magnitude if rng("direction", source).randrange(2) else 8 - magnitude
    match = member == rng("same", source).randrange(2)
    return source, past, past if match else 8 - past


def select(source, rate, flags):
    assert len(flags) == 16 and rate in (1, 3, 5, 7)
    selected = []
    for start in (0, 8):
        choices = {}
        for correct in (True, False):
            ids = [i for i in range(start, start + 8) if bool(flags[i]) == correct]
            assert len(ids) == 4
            rng("previous rows", source, start, correct).shuffle(ids)
            choices[correct] = ids
        draws = rng("previous linkage", source, start)
        for _ in range(4):
            selected.append(choices[draws.randrange(8) < rate].pop())
    assert len(set(selected)) == 8
    return selected


def history(v, entries, flags):
    source, rate, _ = rates(v)
    i = source - 1381
    old = entries[i]
    assert old["version"] == source
    indices = select(source, rate, flags[i])
    return {
        "source": source,
        "positions": indices,
        "logs": np.asarray(old["odds"])[indices, -1].tolist(),
    }


def partition(v, run, role):
    assert role in ROLES and run in (795, 796)
    ids = list(range(8))
    rng("participants", v, run).shuffle(ids)
    first = 4 * ROLES.index(role)
    return sorted(ids[first : first + 2]), ids[first + 2 : first + 4]


def layout(v, run, split, role):
    assert split in fresh.provider.SPLITS
    _, _, rate = rates(v)
    users, donors = partition(v, run, role)
    sources = []
    for j in range(2):
        order = donors.copy()
        rng("donor", v, run, split, role, j).shuffle(order)
        sources.append(order)
    rows = []
    for i, g in enumerate(users):
        rand = rng("current linkage", v, run, split, role, g)
        which = rand.randrange(2)
        linked = rand.randrange(8) < rate
        other = rand.randrange(2) == 1
        pair = tuple(
            g if (linked if n == which else other) else sources[n][i] for n in range(2)
        )
        rows.append((g, pair, which))
    return rows


def assigned(v, data, role, verify=False):
    for run in (795, 796):
        fresh.provider.select_fixture(run)
        scopes = data["groups"][str(run)]
        table = {(s["split"], s["group"]): s for s in scopes}
        assert len(table) == len(scopes) == 16
        for split in fresh.provider.SPLITS:
            for g, origins, which in layout(v, run, split, role):
                current = table[split, g]
                prior = [table[split, j] for j in origins]
                if verify:
                    flags = [
                        trial.panel.receipt.open_record(s, current, j)
                        for j, s in enumerate(prior)
                    ]
                    assert flags == [g == j for j in origins]
                    yield flags[which]
                else:
                    yield current, prior, which
