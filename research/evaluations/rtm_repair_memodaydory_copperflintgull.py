"""Choose verification order before adjusting unseen contributions to the next relation layer."""

import json

import numpy as np
from rtm_repair_memodaydory_maplefernrail import (
    Ledger,
    agent,
    core,
    order,
    revised,
    src,
    winner,
)
from rtm_repair_memodaydory_orchardgreyauk import Archive, plan, trust

SEEDS = range(222101001, 222101005)
CONTROLS = ("rankfree", "uniformfree", "livefree", "auditfree", "oppositefree")
ALT = (
    "dirty",
    "uniformaligned",
    "liveonly",
    "auditall",
    "blind",
    "checked",
    "undo",
    "again",
    "rankonly",
    "opposite",
)


def update(state, book):
    R = state["R"]
    M = state["M"]
    x, r, y = events = state["events"]
    sequence = order(book.seed, book.suspect)
    log = Ledger(R, M, events)
    audit = [book.size, book.level, book.biased]
    choices = {
        key: plan(
            key,
            R,
            M,
            events,
            sequence,
            log,
            s=book.seed,
            audit=audit if key == "influence" else None,
        )
        for key in ("influence", "uniform", "live", "all", "rank", "opposite")
    }
    np.testing.assert_array_equal(
        choices["influence"],
        plan("influence", R, M, events, sequence, log, True, s=book.seed),
    )
    np.testing.assert_array_equal(choices["live"], choices["influence"])
    book.reads = {}
    base = src.snapshot(log, state)
    states = {"dirty": base}
    stats = []
    for key, idx in choices.items():
        target = book.open_view(key, idx)
        diff = idx[y[idx] != target]
        assert np.array_equal(y[diff], -target[y[idx] != target])
        log.flip(diff)
        corrected = src.snapshot(log, state)
        states[key] = corrected
        ext = y.copy()
        ext[idx] = target
        full = Ledger(R, M, (x, r, ext))
        np.testing.assert_array_equal(log.C, full.C)
        np.testing.assert_array_equal(log.y, ext)
        if key == "opposite":
            n, k, num, den = trust(y[idx], target)
            left = np.setdiff1d(sequence, idx)
            C = revised(log, left, num, den)
            np.testing.assert_array_equal(C, revised(full, left, num, den, True))
            corrected["old"] = winner(C)
            state["opstats"] = [
                n,
                k,
                num,
                den,
                int(np.count_nonzero(y[left])),
                len(np.intersect1d(idx, choices["influence"])),
            ]
        if key == "influence":
            n, k, num, den = trust(y[idx], target)
            left = np.setdiff1d(sequence, idx)
            assert len(left) == 192
            C = revised(log, left, num, den)
            direct = revised(full, left, num, den, True)
            np.testing.assert_array_equal(C, direct)
            corrected["old"] = winner(C)
            states["checked"] = src.snapshot(full, state)
            states["checked"]["old"] = winner(direct)
            audit.extend([n, k, num, den, int(np.count_nonzero(y[left]))])
            log.flip(diff)
            states["undo"] = src.snapshot(log, state)
            log.flip(idx)
            states["blind"] = src.snapshot(log, state)
            log.flip(idx)
            log.flip(diff)
            states["again"] = src.snapshot(log, state)
            again = revised(log, left, num, den)
            states["again"]["old"] = winner(again)
            np.testing.assert_array_equal(again, C)
            np.testing.assert_array_equal(log.C, full.C)
            np.testing.assert_array_equal(log.y, ext)
        log.flip(diff)
        np.testing.assert_array_equal(log.y, y)
        np.testing.assert_array_equal(log.C, Ledger(R, M, events).C)
        a, b = base["old"], corrected["old"]
        stats.append(
            [
                len(idx),
                int(target.nbytes),
                int(np.count_nonzero(y[idx])),
                len(diff),
                int(a[0] != b[0]),
                int(set(a[1]) != set(b[1])),
            ]
        )
    state.update(states["influence"])
    state.update(refs=states, reviews=stats, audit=audit)


def trial(seed, k, trained, rate, n=256):
    source = Archive(seed, k)

    def augment(state):
        update(state, source)

    def interpret(key, state, R, F, M, obs, dense=False):
        name = {
            "rankfree": "rank",
            "uniformfree": "uniform",
            "livefree": "live",
            "auditfree": "all",
            "oppositefree": "opposite",
        }.get(key, "influence")
        return agent.transfer(
            R, F, M, obs, state["refs"][name]["old"], dense, stay=key == "static"
        )

    def extend(state, alt, info):
        table = {}
        for key, sub in state["refs"].items():
            table[key] = agent.transfer(
                state["R1"],
                state["F1"],
                state["M1"],
                state["obs"],
                sub["old"],
                key == "checked",
            )
            alias = {
                "uniform": "uniformaligned",
                "live": "liveonly",
                "all": "auditall",
                "rank": "rankonly",
            }.get(key, key)
            if key != "influence":
                alt[alias] = table[key][0]
        for key, ref in [
            ("checked", "influence"),
            ("undo", "dirty"),
            ("again", "influence"),
        ]:
            z, (ids, b), p = table[key]
            v, (j, d), w = table[ref]
            np.testing.assert_array_equal(j, ids)
            for i0, i1 in ((v, z), (b, d), (w, p)):
                if key == "checked":
                    np.testing.assert_allclose(i0, i1, atol=2e-12, rtol=0)
                else:
                    np.testing.assert_array_equal(i0, i1)
        stats = []
        for item, key in zip(
            state["reviews"],
            ("influence", "uniform", "live", "all", "rank", "opposite"),
            strict=True,
        ):
            v, (idx, _), _ = table[key]
            old, (pick, _), _ = table["dirty"]
            stats.extend(
                item + [int(set(idx) != set(pick)), int(np.sum(abs(v - old) > 1e-10))]
            )
        info["reviews"] = stats[:40]
        info["opstats"] = stats[40:] + state["opstats"]
        info["audit"] = state["audit"]

    def after(target, groups, pred, kw, record, state):
        record["compare"].extend(ALT)
        for key, ref in [
            ("checked", "protected"),
            ("undo", "dirty"),
            ("again", "protected"),
        ]:
            np.testing.assert_array_equal(pred[key], pred[ref])
        held = record["held"] & record["req"] & groups.astype(bool)
        stats = []
        for key in ["protected", "uniformaligned", "liveonly", "auditall", "rankonly"]:
            changed = pred[key] != pred["dirty"]
            stats.extend(
                [int(changed.sum()), int((changed & held).sum()), int(changed.any())]
            )
        kw["info"]["impact"] = stats

    return agent.compare(
        seed,
        k,
        trained,
        rate,
        n,
        environment=source.device,
        controls=CONTROLS,
        augment=augment,
        interpret=interpret,
        extend=extend,
        after=after,
    )


def study(seeds):
    return [core.batch(s, trial) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
