"""WHIPBIRD. Direct replay under a paid observation and reversible edits."""

import json

import rtm_repair_memodaydory_caracara as c
import torch

D = 16
CUT = 3


def oracle(potential):
    """Both policies get only the outcome indexed by their own request."""

    def ask(action):
        assert action.dtype == torch.long and action.shape == (len(potential),)
        return potential.gather(1, action[:, None]).flatten()

    return ask


def dense(inputs, respond):
    k, q, v, beta, r = inputs
    n, steps, d = k.shape
    state = k.new_zeros(n, d, d)
    out = torch.empty_like(v)
    turn = torch.ones_like(r)
    for j in range(steps):
        key = k[:, j, :, None]
        innovation = beta[:, j, None] * (v[:, j] - (state * key).sum(1))
        t = state + key * innovation[:, None, :]
        u = t + (turn * r)[:, None, None] * t.tanh()
        offset = torch.where((turn > 0)[:, None, None], u.roll(-1, 2), u.roll(1, 2))
        state = u + offset / 2
        out[:, j] = (state * q[:, j, :, None]).sum(1)
        if j + 1 == CUT:
            action = (out[:, j, 0] >= 0).long()
            turn = respond(action)
    return action, turn, out


def sweep(inputs, col, directions):
    """One final column and its own earlier readouts.

    The offsets at the start are the reachable sums of one choice per
    update (stay or follow the neighbor). The interval shrinks on the
    right for +1 and on the left for -1. The center is always retained.
    """
    k, q, v, beta, r = inputs
    n, _, d = k.shape
    m = len(directions)
    assert m < d
    center = directions.count(-1)
    first = col - center
    indices = [(first + i) % d for i in range(m + 1)]
    state = k.new_zeros(n, d, m + 1)
    read = k.new_empty(n, m)
    for j, side in enumerate(directions):
        key = k[:, j, :, None]
        residual = v[:, j, indices] - (state * key).sum(1)
        t = state + key * (beta[:, j, None] * residual)[:, None, :]
        u = t + (r * side)[:, None, None] * t.tanh()
        if side == 1:
            state = u[:, :, :-1] + u[:, :, 1:] / 2
            indices = indices[:-1]
        else:
            state = u[:, :, 1:] + u[:, :, :-1] / 2
            indices = indices[1:]
            center -= 1
        assert indices[center] == col
        read[:, j] = (state[:, :, center] * q[:, j]).sum(1)
    return read


def direct(inputs, respond):
    _, steps, d = inputs[0].shape
    prefix = (1,) * CUT
    first = sweep(inputs, 0, prefix)
    action = (first[:, -1] >= 0).long()
    turn = respond(action)
    out = torch.empty_like(inputs[2])
    for side in (-1, 1):
        mask = turn == side
        if mask.any():
            batch = tuple(x[mask] for x in inputs)
            path = prefix + (side,) * (steps - CUT)
            for i in range(d):
                out[mask, :, i] = sweep(batch, i, path)
    assert (first - out[:, :CUT, 0]).abs().max().item() <= c.TOL
    assert torch.equal(action, (out[:, CUT - 1, 0] >= 0).long())
    return action, turn, out


def edited(fn, inputs, ask):
    """A single request, then fresh state rebuilds from the same ledger."""
    action, reply, original = fn(inputs, ask)
    reads = [original]
    for sign in (-1, 1, -1):

        def ledger(request, sign=sign):
            assert torch.equal(action, request)
            return reply * sign

        _, event, out = fn(inputs, ledger)
        assert torch.equal(event, reply * sign)
        assert (original[:, :CUT] - out[:, :CUT]).abs().max().item() <= c.TOL
        reads.append(out)
    assert torch.equal(reads[0], reads[2]) and torch.equal(reads[1], reads[3])
    return action, reply, torch.stack(reads)


def cost(d, steps):
    """Per complete rebuild and example. No caching across corrections.

    The initial direct decision sweep is repeated inside column zero
    of the complete readout. Visits count input records, not bytes.
    """

    def triangle(n):
        return n * (n + 3) // 2

    return {
        "dense": {
            "max_columns_before_mix": d,
            "max_retained_columns": d,
            "column_updates": steps * d,
            "record_visits": steps,
            "record_revisits": 0,
            "readout_dots": steps * d,
        },
        "direct": {
            "max_columns_before_mix": steps + 1,
            "max_retained_columns": steps,
            "column_updates": triangle(CUT) + d * triangle(steps),
            "decision_column_updates": triangle(CUT),
            "record_visits": CUT + steps * d,
            "record_revisits": CUT + steps * (d - 1),
            "readout_dots": CUT + steps * d,
        },
        "rebuilds_per_ledger": 4,
        "requests_per_ledger": 1,
    }


def trial(seed):
    rng = torch.Generator().manual_seed(seed)
    inputs = c.samples(rng, D)
    n = len(inputs[0])
    ask = oracle(2 * torch.randint(2, (n, 2), generator=rng) - 1)
    action, reply, a = edited(dense, inputs, ask)
    other, event, b = edited(direct, inputs, ask)
    error = (a - b).abs()
    decision = a[:, :, -1, 0] >= 0
    mismatches = {
        "action": int((action != other).sum()),
        "reply": int((reply != event).sum()),
        "final": int((decision != (b[:, :, -1, 0] >= 0)).sum()),
    }
    assert max(mismatches.values()) == 0 and error.max().item() <= c.TOL
    return {
        "seed": seed,
        "count": n,
        "action_one": int(action.sum()),
        "positive_reply": int((reply > 0).sum()),
        "answer_flips": int((decision[0] != decision[1]).sum()),
        "mismatches": mismatches,
        "error_by_step": error.amax(dim=(0, 1, 3)).tolist(),
    }


def report():
    rows = [trial(seed) for seed in range(5101001, 5101009)]
    totals = {
        key: sum(x[key] for x in rows)
        for key in ("count", "action_one", "positive_reply", "answer_flips")
    }
    return {
        **totals,
        "max_error": max(max(x["error_by_step"]) for x in rows),
        "mismatches": {
            key: sum(x["mismatches"][key] for x in rows)
            for key in ("action", "reply", "final")
        },
        "costs": cost(D, c.STEPS),
        "trials": rows,
        "restored": True,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, separators=(",", ":")))
