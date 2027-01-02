"""Run a fixed-budget two-stage policy using only observations from live SQLite."""

from rtm_migration_db498 import Migration
from rtm_order_dp498 import ALL, PAIRS, actions, advance, length

_STATUS = {"ok": "", "error": "!", "linked": "c", "stale": "d", "null": "s"}


def _call(db, command):
    return command + _STATUS[db.step(command)]


def witness(mode, seed) -> str:
    """Test one prior setting in an independent, rolled-back transaction."""
    db = Migration(mode, seed)
    try:
        result = _call(db, "R")
        if result == "R":
            result += _call(db, "P")
    finally:
        if not db.finish()["restored"]:
            raise RuntimeError("witness changed database")
    return result


def _fragment(db, node, action, left):
    """Select recovery steps from the observed first reply. No speculative SQL."""
    if action not in tuple(actions(node)):
        raise ValueError("invalid policy action")
    observed = _call(db, action)
    if node == "renamed":
        tail = {"K": "", "K!": "MK", "M": "K", "Pc": "K", "Pd": "MK", "Ps": "MK"}[
            observed
        ]
    else:
        tail = {"R": "", "R!": "BMXK", "B": "MXK", "M": "RK", "M!": ""}[observed]
    for command in tail[: left - 1]:
        reply = _call(db, command)
        if reply != command:
            raise RuntimeError("unexpected SQL recovery failure")
        observed += reply
    return observed, left >= 1 + len(tail)


def execute(modes, seed, budget, weights, policy) -> dict:
    """Call policy(node, stage, left, w, valid). Final rows are for scoring only."""
    modes = tuple(modes)
    if modes not in PAIRS or type(budget) is not int or budget < 1:
        raise ValueError("two modes and a positive budget required")
    w = tuple(weights)
    if (
        len(w) != len(PAIRS)
        or not any(w)
        or any(type(v) is not int or v < 0 for v in w)
    ):
        raise ValueError("bad initial weights")
    node, stage, left, valid = "start", 0, budget, ALL
    moves, results = [], []
    while stage < 2 and left:
        active = stage
        db = Migration(modes[stage], seed + stage)
        try:
            while stage == active and left:
                action = policy(node, stage, left, w, valid)
                fragment, complete = _fragment(db, node, action, left)
                moves.append([node, stage, left, action, fragment])
                left -= length(fragment)
                if complete:
                    node, stage, w, valid = advance(
                        node, stage, action, fragment, w, valid
                    )
                elif left:
                    raise RuntimeError("partial fragment before budget exhaustion")
        finally:
            results.append(db.finish())
    return {"moves": moves, "db": results}
