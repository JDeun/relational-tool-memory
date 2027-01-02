"""Score already completed turn trajectories. Never emit dialogue-level values.

The denominator for joint is active_frames. For correct, wrong (nonempty
mistakes) and missed it is active. False positives are nonempty predictions
on empty slots, including those carried over from previous turns.
Transition suffix _correct scores the whole transition class. existing_lost
counts errors where the previous scored prediction was and remains acceptable.
Base op_* and source_* cover every user turn, even where no frame is scored.
Comparisons against inside use scored turns, and positive wins favor the named
method. Post-event comparisons always begin at u+1, excluding the edit itself.
"""

from collections import Counter

from turn_candidates import slate
from turn_data import Public, transition

_OPERATIONS = ("keep", "clear", "dontcare", "write", "fault")
_SOURCES = ("user", "system", "schema", "other", "none", "dontcare", "fault")
_ALTERNATIVES = ("fault", "undo", "snapshot")
_KEYS = (
    "dialogues",
    "turns",
    "calls",
    "frames",
    "active_frames",
    "active",
    "joint",
    "correct",
    "wrong",
    "missed",
    "false_positive",
    "empty_frames",
    "empty_joint",
    "existing_correct",
    "existing_lost",
    "changed_states",
    "changed_fields",
    "won",
    "lost",
    "active_won",
    "active_lost",
    "joint_won",
    "joint_lost",
    "injected",
    "injected_scored",
    "injected_lost",
    "injected_gained",
    "next_changed",
    "propagated",
    "restored",
    "undo_exact",
    "post_turns",
    "post_frames",
    "post_active_frames",
    "post_false_positive",
    "post_active",
    "post_correct",
    "post_joint",
    "undo_recovered",
    "undo_record_changed",
    *("op_" + op for op in _OPERATIONS),
    *("source_" + source for source in _SOURCES),
    *(
        t + tail
        for t in ("add", "keep", "replace", "remove", "empty")
        for tail in ("", "_correct")
    ),
    *(
        path + tail
        for path in _ALTERNATIVES
        for tail in (
            "_changed",
            "_correct",
            "_lost",
            "_gained",
            "_joint",
            "_false_positive",
        )
    ),
)


def vocab(d: Public) -> list[str]:
    """Dialogue-local codec for outputs only. Enumeration is independent of labels."""
    ids = {"": None, "dontcare": None}
    for u in range(len(d.users)):
        for f in range(len(d.fields)):
            for c in slate(d, u, f):
                ids[c.value] = None
    return list(ids)


def _state(records, table, width, counts=None):
    if len(records) != width:
        raise ValueError("Field count mismatch")
    state = []
    for idx, op, source in records:
        if type(idx) is not int or not 0 <= idx < len(table):
            raise ValueError("Invalid dialogue value ID")
        if op not in _OPERATIONS or source not in _SOURCES:
            raise ValueError("Unknown operation or source")
        if counts is not None:
            counts["op_" + op] += 1
            counts["source_" + source] += 1
        state.append(table[idx])
    return state


def _matches(state, gold):
    return [
        v in allowed if allowed else v == ""
        for v, allowed in zip(state, gold, strict=True)
    ]


def _frame(c, state, inside, gold, previous, last):
    ok = _matches(state, gold)
    ref = _matches(inside, gold)
    c["frames"] += 1
    c["changed_states"] += state != inside
    if any(gold):
        c["active_frames"] += 1
        c["joint"] += all(ok)
        c["joint_won"] += all(ok) and not all(ref)
        c["joint_lost"] += all(ref) and not all(ok)
    else:
        c["empty_frames"] += 1
        c["empty_joint"] += all(ok)
    for f, allowed in enumerate(gold):
        t = transition(last[f], allowed)
        c[t] += 1
        c[t + "_correct"] += ok[f]
        c["changed_fields"] += state[f] != inside[f]
        won = ok[f] and not ref[f]
        lost = ref[f] and not ok[f]
        c["won"] += won
        c["lost"] += lost
        if not allowed:
            c["false_positive"] += not ok[f]
            continue
        c["active"] += 1
        c["active_won"] += won
        c["active_lost"] += lost
        c["correct"] += ok[f]
        c["missed"] += state[f] == ""
        c["wrong"] += bool(state[f]) and not ok[f]
        if previous[f] in last[f] and previous[f] in allowed:
            c["existing_correct"] += 1
            c["existing_lost"] += not ok[f]
    return ok


def _post_frame(c, gold, ok, paths):
    """Only actual active label losses can contribute to undo_recovered."""
    c["post_frames"] += 1
    c["post_active_frames"] += any(gold)
    c["post_joint"] += any(gold) and all(ok)
    c["post_active"] += sum(bool(a) for a in gold)
    changed = {k: _matches(v, gold) for k, v in paths.items()}
    for k, flags in changed.items():
        c[k + "_joint"] += any(gold) and all(flags)
    for f, allowed in enumerate(gold):
        if not allowed:
            c["post_false_positive"] += not ok[f]
            for k, flags in changed.items():
                c[k + "_false_positive"] += not flags[f]
            continue
        c["post_correct"] += ok[f]
        for k, flags in changed.items():
            c[k + "_correct"] += flags[f]
            c[k + "_lost"] += ok[f] and not flags[f]
            c[k + "_gained"] += not ok[f] and flags[f]
        c["undo_recovered"] += ok[f] and not changed["fault"][f] and changed["undo"][f]


def _dialogue(c, labels, r, inside, table, width):
    c["dialogues"] += 1
    c["turns"] += len(labels)
    c["calls"] += len(labels) * width
    previous = [""] * width
    last = [frozenset() for _ in range(width)]
    event = r["event"]
    if event is not None:
        u, f, alt = event
        if not (0 <= u < len(labels) - 2 and 0 <= f < width and 0 <= alt < len(table)):
            raise ValueError("Invalid intervention")
        c["injected"] += 1
    propagated = False
    exact = True
    rows = zip(
        labels, r["base"], inside, r["fault"], r["undo"], r["snapshot"], strict=True
    )
    for i, (gold, base, ref, *branches) in enumerate(rows):
        state = _state(base, table, width, c)
        paths = {
            key: _state(records, table, width)
            for key, records in zip(_ALTERNATIVES, branches, strict=True)
        }
        post = event is not None and i > u
        if post:
            c["post_turns"] += 1
            for key, values in paths.items():
                c[key + "_changed"] += values != state
            c["undo_record_changed"] += r["undo"][i] != base
            if i == u + 1:
                c["next_changed"] += paths["fault"] != state
            propagated |= paths["fault"] != state
            exact &= paths["undo"] == state
        if gold is None:
            continue
        ok = _frame(c, state, _state(ref, table, width), gold, previous, last)
        if post:
            _post_frame(c, gold, ok, paths)
        elif event is not None and i == u:
            c["injected_scored"] += 1
            alt_ok = table[alt] in gold[f] if gold[f] else table[alt] == ""
            c["injected_lost"] += ok[f] and not alt_ok
            c["injected_gained"] += alt_ok and not ok[f]
        last, previous = gold, state
    if event is not None:
        # Dialogue counts. Restoration requires matching every later value state.
        c["propagated"] += propagated
        c["undo_exact"] += exact
        c["restored"] += propagated and exact


def score(data, results):
    """Return flat integer counts per method for a single split."""
    if not results or "inside" not in results[0]:
        raise ValueError("Missing inside reference")
    totals = {k: Counter(dict.fromkeys(_KEYS, 0)) for k in results[0]}
    for (d, labels), runs in zip(data, results, strict=True):
        if len(labels) != len(d.users) or runs.keys() != totals.keys():
            raise ValueError("Mismatched turns or methods")
        table = vocab(d)
        for key, r in runs.items():
            _dialogue(
                totals[key], labels, r, runs["inside"]["base"], table, len(d.fields)
            )
    return {k: dict(v) for k, v in totals.items()}
