"""TAKAHE. Circular column coupling and an exact causal-cone replay."""

import json

import rtm_repair_memodaydory_caracara as c
import torch

D = 16


def dense(k, q, v, beta, r):
    """Simultaneously mix columns after each nonlinear write."""
    n, steps, d = k.shape
    state = k.new_zeros(n, d, d)
    read = torch.empty_like(v)
    for j in range(steps):
        key = k[:, j, :, None]
        innovation = v[:, j] - (state * key).sum(1)
        t = state + key * (beta[:, j, None] * innovation)[:, None, :]
        u = t + r[:, None, None] * t.tanh()
        state = u + u.roll(-1, dims=2) / 2
        read[:, j] = (state * q[:, j, :, None]).sum(1)
    return read


def cone_widths(d, steps):
    """Backward dependency count, returned in forward execution order."""
    needed = 1
    plan = []
    for _ in range(steps):
        prior = min(d, needed + 1)
        plan.append((prior, needed))
        needed = prior
    return plan[::-1]


def cone(k, q, v, beta, r):
    """One sweep per final column. Earlier readouts are free of replay.

    The retained columns start at the requested column and proceed to
    the right modulo d. Each update consumes the rightmost column unless
    the complete ring is still needed. Output has no feedback.
    """
    n, steps, d = k.shape
    plan = cone_widths(d, steps)
    read = torch.empty_like(v)
    for col in range(d):
        columns = [(col + offset) % d for offset in range(plan[0][0])]
        state = k.new_zeros(n, d, len(columns))
        for j, (before, after) in enumerate(plan):
            assert state.size(2) == before
            key = k[:, j, :, None]
            diff = v[:, j, columns[:before]] - (key * state).sum(1)
            state = state + key * (diff * beta[:, j, None])[:, None, :]
            state = state + r[:, None, None] * state.tanh()
            if after == d:
                state = state + state.roll(-1, dims=2) / 2
            else:
                state = state[:, :, :-1] + state[:, :, 1:] / 2
            read[:, j, col] = (state[:, :, 0] * q[:, j]).sum(1)
    return read


def costs(d, steps):
    """Per sample logical counts excluding transient copies and scratch.

    One key, beta and query per record visit. Values read only where
    needed. Column writes count nonlinear updates before coupling.
    """

    def count(plan, passes, coupled):
        writes = [i * passes for i, _ in plan]
        return {
            "max_columns_before_mix": max(i for i, _ in plan),
            "max_retained_columns": max(j for _, j in plan),
            "updates_by_step": writes,
            "column_updates": sum(writes),
            "updates_per_original_column": sum(writes) // d,
            "coupled_columns": sum(j * passes for _, j in plan) if coupled else 0,
            "readout_dots": steps * d,
            "input_passes": passes,
            "record_visits": passes * steps,
            "record_revisits": (passes - 1) * steps,
            "value_scalar_reads": sum(writes),
            "value_scalar_rereads": sum(writes) - d * steps,
        }

    return {
        "dense": count([(d, d)] * steps, 1, True),
        "independent": count([(1, 1)] * steps, d, False),
        "cone": count(cone_widths(d, steps), d, True),
    }


def trial(seed):
    inputs = c.samples(torch.Generator().manual_seed(seed), D)
    ref = dense(*inputs)
    out = {}
    for name, fn in (("independent", c.columns), ("cone", cone)):
        gap = (ref - fn(*inputs)).abs().amax(dim=2)
        assert torch.isfinite(gap).all()
        out[name] = {
            "errors_by_step": gap.amax(dim=0).tolist(),
            "mismatch": int((gap.amax(dim=1) > c.TOL).sum()),
            "mismatch_last": int((gap[:, -1] > c.TOL).sum()),
        }
    assert out["cone"]["mismatch"] == 0
    return {"seed": seed, "count": len(ref), **out}


def report():
    trials = [trial(seed) for seed in range(4401501, 4401509)]
    result = {
        "costs": costs(D, c.STEPS),
        "trials": trials,
        "count": sum(x["count"] for x in trials),
    }
    for name in ("independent", "cone"):
        rows = [x[name] for x in trials]
        result[name] = {
            "max_error": max(max(x["errors_by_step"]) for x in rows),
            "last_error": max(x["errors_by_step"][-1] for x in rows),
            "mismatch": sum(x["mismatch"] for x in rows),
            "mismatch_last": sum(x["mismatch_last"] for x in rows),
        }
    return result


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, separators=(",", ":")))
