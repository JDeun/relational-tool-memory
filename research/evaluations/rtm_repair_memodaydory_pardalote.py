"""PARDALOTE. Reusing normalized input projections across trust revisions.

Single-input operation counts, with an eight-row FP64 numerical audit.
The fold and the reference use separate normalized inputs and backends.
"""

import json

import rtm_repair_memodaydory_shama as s
import torch
from torch.nn import functional as F

SIGNAL = (-0.75, -0.25, 0.0, 0.25, 0.75)
ACTION = (2, 0, 4, 1, 3)
ORDERS = {"constant": (1,), "alternating": (1, 3), "cycle": (0, 1, 2, 3, 4)}
POLICIES = ("keep", "drop", "previous")
P = s.P


def request(index):
    groups, m = s.ACTIONS[ACTION[index]]
    spec = s.rows(groups, m)
    return [
        (tag, pos, j)
        for tag, cols in spec.items()
        for pos in ((1,) if tag == "z" else (0, 1))
        for j in cols
    ]


def prune(values, kind, requested):
    if kind == "drop":
        values.clear()
    elif kind == "previous":
        keep = set(requested)
        for key in list(values):
            if key not in keep:
                del values[key]
    elif kind != "keep":
        raise ValueError(kind)


def plan(order, kind, memo):
    """Count projection multiplications only. One scalar slot per case and row."""
    stored = {}
    seen = set()
    totals = {
        "requests": 0,
        "executions": 0,
        "reference": 0,
        "fold": 0,
        "misses": 0,
        "rows": 0,
        "signalMults": 0,
    }
    result = []
    for i in range(16):
        index = order[i % len(order)]
        totals["requests"] += 1
        if not memo or index not in seen:
            keys = request(index)
            prune(stored, kind, keys)
            missed = len(set(keys).difference(stored))
            # Evict old keys before loading any new ones. 'drop' does not carry state.
            stored.update(dict.fromkeys(keys))
            seen.add(index)
            totals["executions"] += 1
            totals["rows"] += len(keys)
            totals["misses"] += missed
            totals["reference"] += 8 * len(keys)
            totals["fold"] += 16 * missed + len(keys)
            # Baseline modulation enters two tokens of width 8, with
            # r*gain, r*shift, and the product with u. Excluded from row counts.
            totals["signalMults"] += 48
        if kind == "drop":
            stored.clear()
        result.append(
            {
                **totals,
                "held": 2 * len(stored),
                "outputSlots": 8 * len(seen) if memo else 0,
            }
        )
    return result


def raw_rows(net, x, gain, shift):
    u = net.norm(x) * net.w["model.layers.0.norm.weight"]
    return u, gain * u + shift


def project(net, parts, cache, index, kind):
    keys = request(index)
    prune(cache, kind, keys)
    miss = 0
    result = {}
    for tag, pos, j in keys:
        key = (tag, pos, j)
        if key not in cache:
            w = net.w[P + tag + "_proj.weight"][j]
            cache[key] = tuple(a[:, pos] @ w for a in parts)
            miss += 1
        a, b = cache[key]
        result.setdefault(tag, []).append(a + SIGNAL[index] * b)
    if kind == "drop":
        cache.clear()
    return {tag: torch.stack(data, 1) for tag, data in result.items()}, miss


def read(net, x, index, z):
    groups, m = s.ACTIONS[ACTION[index]]
    w = net.w
    h, b = len(groups), len(x)
    ix = s.rows(groups, m)
    # Causal convolution, independently unrolled over the two real tokens.
    start = {"v": 0, "k": 24, "q": 42}

    def conv(tag):
        u = z[tag].reshape(b, 2, -1)
        cols = [j + start[tag] for j in ix[tag]]
        filt = w[P + "conv1d.weight"][cols, 0]
        return F.silu(
            torch.stack(
                (u[:, 0] * filt[:, -1], u[:, 0] * filt[:, -2] + u[:, 1] * filt[:, -1]),
                1,
            )
        )

    decay = -w[P + "A_log"][ix["a"]].exp() * F.softplus(
        z["a"].reshape(b, 2, -1) + w[P + "dt_bias"][ix["a"]]
    )
    out = s.parallel(
        conv("q").reshape(b, 2, h, 3),
        conv("k").reshape(b, 2, m, h, 3),
        conv("v").reshape(b, 2, m, 2 * h, 2),
        decay,
        z["b"].reshape(b, 2, m, 2 * h).sigmoid(),
    )
    y = (out[:, -1].flatten(1) * F.silu(z["z"])).reshape(b, h, 4)
    norm = net.norm(y).flatten(1) * w[P + "norm.weight"][ix["z"]]
    h0 = x[:, 1] + norm @ w[P + "out_proj.weight"][:, ix["z"]].T
    return net.layer(h0[:, None], 1)[:, 0]


def trial(seed, order, kind, memo):
    cfg, w, ids = s.fixture(seed, rows=8, length=2)
    net = s.Dory(cfg, w, s.recurrent)
    x = w["model.embed_tokens.weight"][ids]
    gain, shift = torch.randn(
        2, 2, 8, dtype=s.DT, generator=torch.Generator().manual_seed(seed + 100)
    ).tanh()
    parts = raw_rows(net, x, gain, shift)
    cache, outputs = {}, {}
    error = 0.0
    misses = 0
    counts = plan(order, kind, memo)
    for i, row in enumerate(counts):
        index = order[i % len(order)]
        val = SIGNAL[index]
        if not memo or index not in outputs:
            base = s.prefix(
                net, x, (val * gain, val * shift), ACTION[index], s.recurrent
            )
            z, cost = project(net, parts, cache, index, kind)
            misses += cost
            alt = read(net, x, index, z)
            if memo:
                outputs[index] = (base, alt)
        else:
            base, alt = outputs[index]
        if (
            misses != row["misses"]
            or 2 * len(cache) != row["held"]
            or 8 * len(outputs) != row["outputSlots"]
        ):
            raise ArithmeticError("accounting disagrees")
        error = max(error, s.peak(base, alt))
    if error > s.TOL:
        raise ArithmeticError("projection mismatch")
    return error


def study():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    summary = {}
    details = {}
    for name, order in ORDERS.items():
        for kind in POLICIES:
            for memo in (False, True):
                label = f"{name}/{kind}/" + ("memo" if memo else "raw")
                rows = plan(order, kind, memo)
                errs = [
                    trial(seed, order, kind, memo) for seed in range(4301201, 4301205)
                ]
                summary[label] = {
                    "firstWin": next(
                        (r["requests"] for r in rows if r["fold"] < r["reference"]),
                        None,
                    ),
                    **rows[-1],
                    "maxHeld": max(r["held"] for r in rows),
                    "maxError": max(errs),
                }
                details[label] = {"counts": rows, "errors": errs}
    return {
        "summary": summary,
        "details": details,
        "note": "Per row of inputs. Reference, fold count only six linear projections and combining the two coefficients. A common output memo holds eight scalars per distinct signal for each method. Drop evicts after each call. Previous means previous executed row set. Held excludes temporary tensors, input, precomputed normalized and modulated inputs, and original weights. No runtime or RSS inference.",
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":"), allow_nan=False))
