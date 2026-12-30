"""Calibrate a mode prior interval and pay for every deferred exact update."""

import json

import numpy as np
import rtm_repair_memodaydory_mistleaflark as h
import torch
from rtm_repair_memodaydory_mistleaflark import a, f, m, r, t, v

SEEDS = range(253501001, 253501005)
RULES = ("normal", "sum", "blind", "opposite", "flat")
ARMS = (
    "memory",
    "direct",
    "analytic",
    "fast",
    "late",
    "linear",
    "static",
    "blind",
    "opposite",
    "flat",
    "now",
)


def model(stream, coef, rule):
    if rule == "flat":
        return [(mat.ravel() @ pool, np.zeros(0), 0.5) for mat, pool, _ in stream]
    return h.model(stream, coef, rule)


def radius(dev, coef, rule):
    return max(
        abs(p - q)
        for stream, true in dev
        for (_, p), (_, _, q) in zip(true, model(stream, coef, rule), strict=True)
    )


def trim(mat, pool, lo, hi, p, radius):
    left = max(lo, p - radius)
    right = min(hi, p + radius)
    if left > right:
        return None
    return h.certify(mat, pool, left, right)


def decide(stream, fast, width):
    mem = None
    lo = hi = 0.5
    cursor = 0
    log = []
    signs = []
    path = []
    for n, ((mat, pool, sign), (_, _, prior)) in enumerate(
        zip(stream, fast, strict=True)
    ):
        answer = h.certify(mat, pool, lo, hi)
        safe = answer is not None
        if not safe:
            answer = trim(mat, pool, lo, hi, prior, width)
        needed = answer is None
        cost = 0
        if needed:
            if mem is None:
                mem = t.start()
            cost = n - cursor
            while cursor < n:
                mem = t.advance(mem, log[cursor], cursor, signs)
                cursor += 1
            answer = f.rank(h.probs(mat, t.mode(mem)[1]) @ pool)
        path.append(
            (answer, needed, cost, safe, None if mem is None else mem.tobytes())
        )
        signs.append(sign)
        log.append(mat.sum(1))
        lo, hi = h.bounds(lo, hi, log[-1])
    assert sum(q[2] for q in path) == cursor
    return path


def restore(stream, coef, width, base, rows):
    fault = None
    for damaged in (True, False, True, False):
        revised = [
            (m, p, s ^ int(damaged and i in (3, 9, 15)))
            for i, (m, p, s) in enumerate(stream)
        ]
        quick = model(revised, coef, "normal")
        path = decide(revised, quick, width)
        if damaged and fault is None:
            fault = quick, path
        x, y = fault if damaged else (base, rows)
        assert path == y
        for fresh, b in zip(quick, x, strict=True):
            assert fresh[2] == b[2] and all(
                v.tobytes() == w.tobytes()
                for v, w in zip(fresh[:2], b[:2], strict=True)
            )
    return fault[1]


def validate(seed, k, counts, coefs, widths):
    trace = f.collect(seed, 4, k, counts)
    stream = h.encode(trace)
    quick = {name: model(stream, coefs[name], name) for name in RULES}
    paths = {name: decide(stream, quick[name], widths[name]) for name in RULES}
    net = coefs["normal"]
    fast = quick["normal"]
    memory = paths["normal"]
    ref = model(stream, net, "ref")
    external = decide(stream, ref, widths["normal"])
    fault = restore(stream, net, widths["normal"], fast, memory)
    late = model(stream, net, "late")
    strict = h.route(stream, fast, 1)
    true = h.exact(stream)
    pending = []
    for n, (_, s, i, mat, out, pool, _, _) in enumerate(trace):
        j, p = true[n]
        main, backup, work, cert, _ = memory[n]
        np.testing.assert_allclose(fast[n][1], ref[n][1], rtol=0, atol=1e-12)
        assert memory[n] == external[n]
        assert strict[n][0] == j
        miss = abs(p - fast[n][2]) > widths["normal"] + 1e-12
        if backup or cert or not miss:
            assert j == main
        test = n in (6, 12, 18)
        scores = {
            "memory": main,
            "direct": external[n][0],
            "analytic": j,
            "fast": f.rank(fast[n][0]),
            "linear": paths["sum"][n][0],
            "static": f.rank(quick["sum"][n][0]),
            "late": f.rank(late[n][0]),
            "now": f.rank(mat.ravel() @ pool),
        }
        scores.update(
            {name: paths[name][n][0] for name in ("blind", "opposite", "flat")}
        )
        diag = {
            "revision": int(test),
            "restored": int(test and main != fault[n][0]),
            "miss": int(miss),
            "backup": int(backup),
            "cert": int(cert),
            "steps": work,
            "catchup": max(0, work - 1),
            "lazy": strict[n][3],
            "linear": paths["sum"][n][2],
            "flat": paths["flat"][n][2],
            "alloc": int(n == 0 and any(q[1] for q in memory)),
            "filtered": int(miss and (backup or cert)),
            "trust": int(not backup and not cert),
        }
        pending.append(
            (
                s,
                {key: out[value] for key, value in scores.items()},
                {key: i for key in ARMS},
                diag,
            )
        )
    return v.finish(pending, ARMS, r.split(seed, 4, k))


def batch(seed):
    counts = m.train(seed, f.z.Clock)
    traces = f.streams(seed, counts)
    fit = traces[:24]
    y = f.labels(fit)
    net = h.train(fit, y)
    coefs = {key: net for key in RULES}
    coefs["sum"] = h.train(fit, y, True)
    dev = [(stream, h.exact(stream)) for stream in map(h.encode, traces[24:])]
    widths = {key: radius(dev, coefs[key], key) for key in RULES}
    return [validate(seed, k, counts, coefs, widths) for k in range(8)]


def study(seeds):
    torch.set_num_threads(1)
    return {
        "version": a.version(),
        "torch": str(torch.__version__),
        "batches": [batch(seed) for seed in seeds],
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
