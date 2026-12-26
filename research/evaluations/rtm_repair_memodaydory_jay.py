"""JAY. Repair D's source pointer and replay the suffix from the saved ABC state."""

import json
import sys
from pathlib import Path
from random import Random
from typing import NamedTuple

import rtm_repair_memodaydory_ibis as ibis
import rtm_repair_memodaydory_osprey as osprey
import rtm_repair_memodaydory_robin as robin
import torch

SEEDS = (1754501, 1754502, 1754503)
Q8 = (2, 3, 5, 6)
TOL = 1e-9


class Trace(NamedTuple):
    discrete: torch.Tensor
    caches: torch.Tensor
    reads: torch.Tensor
    scores: torch.Tensor


def events(device, seed):
    rng = Random(seed)
    hw = ibis.wiring(device)
    rows, links = [], []
    for q8 in Q8 * 32:
        x, y, r = (rng.choice(ibis.S) for _ in range(3))
        t = -1 if rng.randrange(8) < q8 else 1
        links.append(rng.randrange(2))
        # Retain an immutable independent D even when the current link hides it.
        rows.append(ibis.trial(rng, hw, (x, y, r, t), 0))
    return (
        torch.tensor(rows, dtype=robin.DT),
        torch.tensor(Q8 * 32, dtype=robin.DT) / 8,
        torch.tensor(links, dtype=torch.bool),
    )


def observe(rows, source, action):
    """Resolve only requests, scattering the result to the requested position."""
    idx = (action != 0).nonzero().flatten()
    slot = action[idx] - 1
    col = torch.where(slot == 0, source[idx], slot + 5)
    obs = rows.new_zeros((len(idx), 3))
    obs[torch.arange(len(idx)), slot] = rows[idx, col]
    return idx, obs


def snapshot(stage):
    state, logits, joint, gate = stage
    cache = [v.flatten(1) for c in state.caches for v in c]
    cache.extend((state.edited.flatten(1), state.query.flatten(1)))
    return (
        torch.cat(cache, 1),
        osprey.recover(state),
        torch.cat((logits, joint.flatten(1), gate), 1),
    )


def prefix(stack, params, rows, q):
    state = robin.start(stack, len(rows), "mid")
    return robin.step(stack, params, "mid", state, rows[:, :3], q, 0)


def replay(stack, params, first, rows, q, source):
    linked = source == 4
    z = torch.cat((rows[:, 3:5], 2 * linked[:, None] - 1), 1)
    second = robin.step(stack, params, "mid", first[0], z, q, 1)
    state, ans, joint, _ = second
    action = robin.choose(ans, joint, linked)
    idx, obs = observe(rows, source, action)
    before = ans.argmax(1)
    answer = before.clone()
    response = torch.zeros_like(action)
    # Unrequested rows have no third step. Zero padding is for comparison only.
    middle = snapshot(second)
    end = [torch.zeros_like(v) for v in middle]
    if len(idx):
        selected = state._replace(
            caches=robin.a.select(state.caches, idx),
            edited=state.edited[idx],
            query=state.query[idx],
        )
        last = robin.step(stack, params, "mid", selected, obs, q[idx], 2)
        response[idx] = obs.sum(1).long()
        answer[idx] = last[1].argmax(1)
        for dest, v in zip(end, snapshot(last), strict=True):
            dest[idx] = v
    return Trace(
        torch.stack((action, answer, response, before), 1),
        *(
            torch.cat(parts, 1)
            for parts in zip(snapshot(first), middle, end, strict=True)
        ),
    )


def compare(left, right, idx=slice(None)):
    if not torch.equal(left.discrete[idx], right.discrete[idx]):
        raise ArithmeticError("action, response or answer changed")
    errors = {}
    for key in ("caches", "reads", "scores"):
        delta = getattr(left, key)[idx] - getattr(right, key)[idx]
        err = float(delta.abs().max())
        if not err <= TOL:
            raise ArithmeticError(f"{key} disagree")
        errors[key] = err
    return errors


@torch.no_grad()
def audit(model, seed):
    rows, q, truth = events(model["device"], seed)
    stack = robin.a.t.make(model["seed"])
    params = [torch.tensor(v, dtype=robin.DT) for v in model["models"]["mid"]["params"]]
    first = prefix(stack, params, rows, q)
    # Columns 4 and 5 designate U and the independent D respectively.
    source = 4 + truth.long()
    original = replay(stack, params, first, rows, q, source)
    current = original
    phases = []
    for name, expected in (
        ("original", ~truth),
        ("correct", truth),
        ("undo", ~truth),
        ("redo", truth),
    ):
        previous = current
        preserved = 0
        if name != "original":
            # Split the edit so each half can act as an untouched control.
            for part in (0, 1):
                edit = torch.arange(len(rows)) // (len(rows) // 2) == part
                source[edit] = 9 - source[edit]
                after = replay(stack, params, first, rows, q, source)
                compare(after, current, ~edit)
                preserved += int((~edit).sum())
                current = after
        expected_source = torch.where(expected, 4, 5)
        if not torch.equal(source, expected_source):
            raise ArithmeticError("incorrect source restoration")
        fresh = replay(
            stack, params, prefix(stack, params, rows, q), rows, q, expected_source
        )
        errors = compare(current, fresh)
        if name == "undo":
            compare(current, original)
        if name == "correct":
            corrected = current
        if name == "redo":
            compare(current, corrected)
        changed = (previous.discrete != current.discrete).sum(0)
        phases.append(
            {
                "phase": name,
                "max_error": errors,
                "unaffected_rows_checked": preserved,
                "action_changed": int(changed[0]),
                "answer_changed": int(changed[1]),
                "discrete_mismatches": 0,
            }
        )
    return {
        "seed": seed,
        "device": model["device"],
        "rows": len(rows),
        "linked_after_correction": int(truth.sum()),
        "phases": phases,
    }


if __name__ == "__main__":
    robin.a.t.setup()
    models = json.loads(Path(sys.argv[1]).read_text())
    if (
        tuple(m["device"] for m in models) != ibis.SEEDS
        or tuple(m["seed"] for m in models) != robin.SEEDS
    ):
        raise ValueError("unexpected model order")
    runs = [audit(m, s) for m, s in zip(models, SEEDS, strict=True)]
    print(
        json.dumps(
            {"study": "JAY", "mode": "mid", "q_eighths": Q8, "tol": TOL, "runs": runs},
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
    )
