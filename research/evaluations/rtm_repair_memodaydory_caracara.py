"""CARACARA. Does nonlinear rank growth force dense recurrent storage?"""

import json

import torch
from torch.nn import functional as F

WIDTHS = (4, 8, 16)
STEPS = 6
TOL = 1e-9


def samples(rng, d):
    shape = (32, STEPS, d)

    def draw():
        return torch.randn(*shape, dtype=torch.float64, generator=rng)

    k, q = F.normalize(draw(), dim=-1), F.normalize(draw(), dim=-1)
    v = draw()
    beta = torch.rand(*shape[:2], dtype=k.dtype, generator=rng)
    assert ((beta > 0) & (beta < 1)).all()
    r = (2 * torch.randint(4, (32,), generator=rng).to(k.dtype) - 3) / 4
    return k, q, v, beta, r


def ranks(s):
    sigma = torch.linalg.svdvals(s)
    return (sigma > sigma[:, :1] * 1e-10).sum(1)


def dense(k, q, v, beta, r):
    n, steps, d = k.shape
    s = k.new_zeros(n, d, d)
    read = torch.empty_like(v)
    measured = {}
    for j in range(steps):
        key = k[:, j, :, None]
        diff = v[:, j] - (s * key).sum(1)
        t = s + key * (beta[:, j, None] * diff)[:, None, :]
        s = t + r[:, None, None] * t.tanh()
        read[:, j] = (q[:, j, :, None] * s).sum(1)
        if j in (0, steps - 1):
            measured[j] = ranks(s)
    return read, measured


def columns(k, q, v, beta, r):
    """Only the readout buffer survives from one column to the next."""
    n, steps, d = k.shape
    read = torch.empty_like(v)
    for col in range(d):
        s = k.new_zeros(n, d)
        for j in range(steps):
            key = k[:, j]
            innovation = beta[:, j] * (v[:, j, col] - (s * key).sum(1))
            s = s + innovation[:, None] * key
            s = s + r[:, None] * s.tanh()
            read[:, j, col] = (q[:, j] * s).sum(1)
    return read


def backward_linear(k, q, v, beta):
    """Exact reverse linear expansion when the nonlinear write is off."""
    read = torch.zeros_like(v)
    for j in range(k.shape[1]):
        query = q[:, j]
        for i in reversed(range(j + 1)):
            a = (query * k[:, i]).sum(1) * beta[:, i]
            read[:, j] += a[:, None] * v[:, i]
            query = query - a[:, None] * k[:, i]
    return read


def cost(d, passes):
    """Per sample logical counts. Excludes diagnostic SVD and temporaries.

    At each visit a key can be reused for prediction and update. The same
    relation scalar can be kept across passes. Each value scalar is used
    once even when keys, queries and beta are reread. Columns require
    rewindable inputs. Dense recurrence also works on a single stream.
    """
    return {
        "state_entries": d * d // passes,
        "input_passes": passes,
        "extra_visits_to_update_records": (passes - 1) * STEPS,
        "key_scalar_reads": d * STEPS * passes,
        "query_scalar_reads": d * STEPS * passes,
        "beta_reads": STEPS * passes,
        "value_scalar_reads": d * STEPS,
        "readout_entries": d * STEPS,
        "length_d_dots": 2 * d * STEPS,
        "state_element_updates": STEPS * d * d,
        "tanh": STEPS * d * d,
    }


def trial(seed, rng, d):
    k, q, v, beta, r = samples(rng, d)
    y, rank = dense(k, q, v, beta, r)
    y0, rank0 = dense(k, q, v, beta, r * 0)
    linear = backward_linear(k, q, v, beta)
    direct = columns(k, q, v, beta, r)
    check = (y0 - linear).abs().max().item()
    err = (y - direct).abs().max().item()
    assert max(check, err) <= TOL
    gap = (y - linear).abs().amax(dim=-1)
    return {
        "seed": seed,
        "column_error": err,
        "linear_control_error": check,
        "linear_gap": gap.max().item(),
        "linear_mismatch": int((gap.amax(dim=1) > TOL).sum()),
        "linear_gap_first": gap[:, 0].max().item(),
        "linear_gap_last": gap[:, -1].max().item(),
        "first": rank[0].tolist(),
        "last": rank[STEPS - 1].tolist(),
        "first_zero": rank0[0].tolist(),
        "last_zero": rank0[STEPS - 1].tolist(),
    }


def report():
    results = {str(d): [] for d in WIDTHS}
    for seed in range(4401401, 4401409):
        rng = torch.Generator().manual_seed(seed)
        for d in WIDTHS:
            results[str(d)].append(trial(seed, rng, d))
    output = {}
    for d in WIDTHS:
        rows = results[str(d)]
        output[str(d)] = {
            "dense": cost(d, 1),
            "columns": cost(d, d),
            "trials": rows,
            "count": sum(len(row["first"]) for row in rows),
            "linear_mismatch": sum(row["linear_mismatch"] for row in rows),
            "maxima": {
                key: max(row[key] for row in rows)
                for key in (
                    "column_error",
                    "linear_control_error",
                    "linear_gap",
                    "linear_gap_first",
                    "linear_gap_last",
                )
            },
            "mean_rank": {
                key: sum(sum(row[key]) for row in rows)
                / sum(len(row[key]) for row in rows)
                for key in ("first", "last", "first_zero", "last_zero")
            },
        }
    return output


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, separators=(",", ":")))
