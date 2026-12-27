"""KNIFETAIL. One fixed-action correction at a known paid coordinate.

The domain is the original optimal purchase tree. Holding its actions fixed,
each row contains the current output and the outputs of every single sign
flip, even when a flipped record would have led to other actions. The old
sign is not supplied. With a known action sequence, unequal rows need
different codes: the unchanged query or one edit separates them. Indexing
distinct rows attains this bound. Take the maximum bit length across
schedules, since the schedule is external. These post-history codes need
not support arbitrary further edits, streaming updates or audit of raw data.

One explicit construction keeps a dense encoder addressed by all n raw
sign bits (unreachable entries are don't-cares) and a decoder indexed by
the code and query. Posterior outputs are primitive nonnegative integer
vectors. Divide by their sum for the exact joint law. Report packed table
payload without metadata, rounded machine words or a separate dictionary.
Tables are shared across histories, not charged as per-record memory.
Raw storage plus replay instead needs no such precomputed lookup tables.
"""

import json
from collections import defaultdict
from fractions import Fraction as Q
from functools import cache
from itertools import product

import rtm_repair_memodaydory_ribbonray as r


def bits(count):
    if count < 1:
        raise ValueError("empty domain")
    return (count - 1).bit_length()


def edits(log):
    """Identity first, then X before Y within each time point."""
    yield log
    for t, receipt in enumerate(log):
        for j, sign in enumerate(receipt):
            updated = receipt[:j] + (-sign,) + receipt[j + 1 :]
            yield log[:t] + (updated,) + log[t + 1 :]


def trajectories(model, t, prior, log, mass):
    action = r.choose(model, t, prior)[0]
    for obs, p, post in r.outcomes(model, t, prior, action):
        path = log + (obs,)
        if t + 1 == r.END:
            yield path, mass * p, post
        else:
            yield from trajectories(model, t + 1, r.step(model, post), path, mass * p)


def replay(model, log):
    state = r.start(model)
    for t, obs in enumerate(log):
        if t:
            state = r.step(model, state)
        state = next(
            post
            for reply, _, post in r.outcomes(model, t, state, len(obs))
            if obs == reply
        )
    return state


def integrate(model, log):
    """Independent integer path expansion, retaining the last (U,V0,V1)."""
    initial, den = model.initial.as_integer_ratio()
    stay, total = ((1 + model.rho) / 2).as_integer_ratio()
    x, scale = (model.bias * Q(9, 16)).as_integer_ratio()
    weights = defaultdict(int)
    for a, b in product((1, -1), repeat=2):
        v = a, b
        if model.kind == "single":
            prior = int(a > 0) + int(b > 0)
        else:
            prior = (3 if a > 0 else 1) if a == b else 0
        if not prior:
            continue
        for u in product((1, -1), repeat=len(log)):
            w = prior * (initial if u[0] > 0 else den - initial)
            for t, receipt in enumerate(log):
                if t:
                    w *= stay if u[t] == u[t - 1] else total - stay
                if receipt:
                    w *= scale + x * receipt[0] * u[t] * v[t % 2]
                if len(receipt) == 2:
                    w *= 16 + 9 * receipt[1] * v[t % 2]
            weights[u[-1], a, b] += w
    return r.ray(weights[h] for h in r.STATES)


def coordinate(actions, index):
    for t, n in enumerate(actions):
        if index < n:
            return t, "XY"[index]
        index -= n
    raise IndexError("unknown correction")


def codebook(actions, rows, cell_bits):
    """Construct and verify both tables. Also condition on free current output."""
    n = sum(actions)
    table = []
    index = {}
    encoder = [None] * (1 << n)
    groups = defaultdict(set)
    first = {}
    witness = None
    for history, row in rows.items():
        assert tuple(map(len, history)) == actions and len(row) == n + 1
        address = sum((s < 0) << j for j, s in enumerate(sum(history, ())))
        assert encoder[address] is None
        if row not in index:
            index[row] = len(table)
            table.append(row)
        code = index[row]
        encoder[address] = code
        groups[row[0]].add(code)
        old = first.setdefault(row[0], history)
        if witness is None and rows[old] != row:
            k = next(j for j in range(1, n + 1) if rows[old][j] != row[j])
            witness = {
                "logs": [old, history],
                "current": row[0],
                "flip_time_zero_based_and_channel": coordinate(actions, k - 1),
                "after": [rows[old][k], row[k]],
            }
    for history, row in rows.items():
        raw = 0
        for sign in reversed(sum(history, ())):
            raw = 2 * raw + (sign == -1)
        assert table[encoder[raw]] == row
    width = bits(len(table))
    extra = max(map(len, groups.values()))
    assert (extra > 1) == (witness is not None)
    cells = len(table) * (n + 1)
    return {
        "current_classes": len(groups),
        "classes": len(table),
        "bits": width,
        "bits_if_current_output_free": bits(extra),
        "encoder_slots": len(encoder),
        "encoder_bits": width * len(encoder),
        "decoder_cells": cells,
        "decoder_cell_bits": cell_bits,
        "decoder_bits": cells * cell_bits,
        "ambiguous_current_classes": sum(len(g) > 1 for g in groups.values()),
        "collision": witness,
    }


def schedule(actions, rows, prob):
    states = {s for row in rows.values() for s in row}
    width = max(max(s) for s in states).bit_length()
    predictions = {log: tuple(map(r.answer, row)) for log, row in rows.items()}
    joint = codebook(actions, rows, 8 * width)
    answer = codebook(actions, predictions, 1)
    n = sum(actions)
    assert answer["classes"] <= joint["classes"] <= len(rows) <= 2**n
    return {
        "actions": actions,
        "mass": prob,
        "histories": len(rows),
        "raw_bits": n,
        "reachable_index_bits": bits(len(rows)),
        "queries_per_history": n + 1,
        "distinct_joint_outputs": len(states),
        "answer": answer,
        "joint": joint,
    }


def study(model):
    @cache
    def verified(log):
        post = replay(model, log)
        assert post == integrate(model, log)
        return post

    grouped = defaultdict(dict)
    mass = defaultdict(Q)
    for log, prob, last in trajectories(model, 0, r.start(model), (), Q(1)):
        actions = tuple(map(len, log))
        row = tuple(verified(alt) for alt in edits(log))
        assert log not in grouped[actions] and row[0] == last and prob > 0
        grouped[actions][log] = row
        mass[actions] += prob
    assert sum(mass.values()) == 1
    schedules = [schedule(key, grouped[key], mass[key]) for key in sorted(grouped)]
    summary = {}
    for label in ("answer", "joint"):
        data = [s[label] for s in schedules]
        summary[label] = {
            "max_classes": max(a["classes"] for a in data),
            "bits": max(a["bits"] for a in data),
            "bits_if_current_output_free": max(
                a["bits_if_current_output_free"] for a in data
            ),
            "schedules_with_collision": sum(a["collision"] is not None for a in data),
            "total_classes": sum(a["classes"] for a in data),
            "decoder_cells": sum(a["decoder_cells"] for a in data),
            "encoder_bits": sum(a["encoder_bits"] for a in data),
            "decoder_bits": sum(a["decoder_bits"] for a in data),
        }
    return {
        "model": model._asdict(),
        "raw_bits": max(s["raw_bits"] for s in schedules),
        "reachable_index_bits": max(s["reachable_index_bits"] for s in schedules),
        "histories": sum(s["histories"] for s in schedules),
        "single_edits": sum(s["histories"] * s["raw_bits"] for s in schedules),
        "verified_distinct_logs": verified.cache_info().currsize,
        "summary": summary,
        "schedules": schedules,
    }


def main():
    cases = [
        study(r.Model(kind, Q(9, 16), Q(1, 2), Q(13, 16), fee))
        for kind, fee in product(r.KINDS, (Q(1, 40), Q(1, 20)))
    ]
    print(
        json.dumps(
            {"scope": __doc__, "cases": cases},
            default=str,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
