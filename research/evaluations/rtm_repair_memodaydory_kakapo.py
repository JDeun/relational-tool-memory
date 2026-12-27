"""KAKAPO. Backward query replay in the GRASSBIRD two-token task.

Use the same projections and convolution, recomputing routing and both
readouts from this path's own inputs. No prior innovation or state matrix.
"""

import json
import math

import rtm_repair_memodaydory_grassbird as g
import torch
from torch.nn import functional as F


def backward(query, result, keys, values, rates):
    """Read affine updates backwards, separately for each value head.

    If S' = (I - beta k k^T) S + beta k v^T, then
    q^T S' = (q - a k)^T S + a v^T with a = beta (q^T k).
    """
    for t in reversed(range(keys.size(1))):
        key = keys[:, t].repeat_interleave(2, 1)
        a = rates[:, t, :, None] * (query * key).sum(-1, keepdim=True)
        result = result + a * values[:, t]
        query = query - a * key
    return query, result


def replay(q, k, v, beta, decay, prior):
    query = q.repeat_interleave(2, 1)
    result = query.new_zeros(*query.shape[:-1], 2)
    raw = k, v, beta
    query, result = backward(query, result, *raw)
    if prior is not None:
        # The decay belongs between tokens, not between subupdates.
        _, result = backward(query * decay[..., None], result, *prior)
    # Nothing remains to be read from the zero initial state.
    return result / math.sqrt(3), raw if prior is None else None


def select(previous, which, groups):
    packed, (k, v, beta) = previous
    heads = [2 * i + j for i in groups for j in (0, 1)]
    idx = which.nonzero().flatten()[:, None]
    return packed[which], (
        k[idx, :, list(groups)].transpose(1, 2),
        v[idx, :, heads].transpose(1, 2),
        beta[idx, :, heads].transpose(1, 2),
    )


def run(net, x, d, r, context, *, full=False, write=True):
    first, previous = g.step(net, x[:, 0], replay, 4)
    p = (1.25 * g.dot(first, d)).tanh()
    group = (g.dot(first - x[:, 0], d) > 0).long()
    route = group + 2 * ((p * r).abs() < 0.25).long()
    if full:
        route.fill_(4)
    b = g.dot(x[:, 1], d)
    written = x[:, 1]
    if write:
        written = written + (2 * g.combine(p, b, r, context) - b)[:, None] * d
    last = torch.empty_like(written)
    for j, (groups, _) in enumerate(g.ROUTES):
        which = route == j
        if which.any():
            y, _ = g.step(
                net, written[which], replay, j, select(previous, which, groups)
            )
            last[which] = y
    return g.Trace(first, route, written, net.layer(last[:, None], 1)[:, 0])


def cost(j):
    """Per pair. Count logical entries, not backing buffers or peak RSS.

    Two heads per group. Each subupdate uses 3 key, 4 value and 2 beta
    entries. A backward scan carries 3 query and 2 result scalars per
    head, plus a coefficient per head. Excludes intermediate products,
    tensor copies, indexing, residuals and projection scratch. Packed
    convolution inputs are shared with GRASSBIRD. The implementation
    indexes all 48 packed columns by batch before slicing by route.
    """
    groups, m = g.ROUTES[j]
    h = len(groups)
    return {
        "first_convolution": 48,
        "first_cached_k_v_beta": 54,
        "first_query_result": 20,
        "first_coefficients": 4,
        "second_convolution_columns_used": h * (7 * m + 3),
        "second_cached_k_v_beta_used": h * 27,
        "second_current_k_v_beta": h * 9 * m,
        "second_query_result": h * 10,
        "second_coefficients": h * 2,
        "first_input_reprojections": 0,
        "first_cache_revisits": 1,
        "first_head_updates_revisited": h * 6,
        "total_head_updates": 12 + 2 * h * (3 + m),
        "projection_dots": g.cost(j)["projection_dots"],
    }


def trial(seed):
    cfg, w, _ = g.fixture(seed, rows=1, length=2)
    net = g.Dory(cfg, w, g.recurrent)
    rng = torch.Generator().manual_seed(seed + 20000)
    d = F.normalize(torch.randn(8, dtype=g.D, generator=rng), dim=0)
    x = torch.randn(256, 2, 8, dtype=g.D, generator=rng)
    r = (2 * torch.randint(4, (256,), generator=rng).to(g.D) - 3) / 4
    context = torch.randint(2, (256,), generator=rng).bool()
    all_groups = torch.full((len(x),), 4)
    report = {}
    for label, signal in (("raw", r), ("reversed", -r), ("zero", r * 0)):
        for full in (False, True):
            actual = run(net, x, d, signal, context, full=full)
            reference = g.run(
                net, x, d, signal, context, route=all_groups if full else None
            )
            error = g.maximum(actual, reference)
            mismatch = int(
                ((g.dot(actual.last, d) > 0) != (g.dot(reference.last, d) > 0)).sum()
            )
            counts = actual.route.bincount(minlength=5).tolist()
            assert error <= g.TOL and mismatch == 0 and sum(counts) == len(x)
            report[label + ("_full" if full else "")] = {
                "routes": counts,
                "max_error": error,
                "sign_mismatch": mismatch,
                "first_cache_revisits": len(x),
                "first_head_updates_revisited": sum(
                    n * cost(i)["first_head_updates_revisited"]
                    for i, n in enumerate(counts)
                ),
            }
    plain = run(net, x, d, r, context, full=True, write=False)
    native = net.layer(x, 0)
    native_error = max(
        (plain.first - native[:, 0]).abs().max().item(),
        (plain.last - net.layer(native, 1)[:, 1]).abs().max().item(),
    )
    assert native_error <= g.TOL
    return {"seed": seed, "native_error": native_error, "report": report}


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(
        json.dumps(
            {
                "costs": [cost(i) for i in range(5)],
                "trials": [trial(seed) for seed in range(4401101, 4401109)],
            },
            sort_keys=True,
            separators=(",", ":"),
        )
    )
