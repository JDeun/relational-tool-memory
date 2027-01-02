"""Interleaved component costs for one existing configuration, one request."""

import gc
import json
import sys
from time import perf_counter_ns as tick
from types import SimpleNamespace

import numpy as np
from field_cache import Cache
from field_lab import audit_key, edited, encode, scores
from field_parser import Service
from field_policy import choose, decode, pick, update
from verify_field import read

VARIANTS = [
    (m, s) for m in ("inside", "external", "mixed") for s in ("dense", "sparse")
]


def dense(W, roots):
    values = np.empty((len(W) + 1, *roots.shape))
    values[0] = roots
    for i, layer in enumerate(W):
        np.matmul(layer, values[i], out=values[i + 1])
    return SimpleNamespace(weights=W, values=values)


def replace(c, i, j, row, sparse):
    if sparse:
        c.replace(i + 1, j, row)
    else:
        c.weights[i, j] = row
        for a, layer in enumerate(c.weights):
            np.matmul(layer, c.values[a], out=c.values[a + 1])


def inspect(c, action, reply, sparse):
    if sparse:
        update(c, action, reply)
    else:
        lev, j, k = decode(action, len(c.values[0]))
        row = c.weights[lev - 1, j].copy()
        if reply:
            row.fill(0)
            row[k] = 1
        else:
            row[k] = 0
            row /= row.sum()
        replace(c, lev - 1, j, row, False)


def sample(record, states, method, backend, live):
    public = record["public"]
    sparse = backend == "sparse"
    t = public["target"]
    w = len(public["groups"][0])
    start = tick()
    data, roots = encode(public)
    converted = tick()
    W = scores(data, states, method).reshape(-1, w, w)
    fitted = tick()
    c = Cache(W, roots) if sparse else dense(W, roots)
    constructed = tick()
    act = choose(c, t, public["cost"])
    selected = tick()
    reply = live.probe(*decode(act, w)) if act >= 0 else None
    queried = tick()
    if act >= 0:
        inspect(c, act, reply, sparse)
    result = pick(c.values[-1, t])
    stop = tick()
    # Separate audit timeline. Never carry the optional query into this state.
    key = audit_key(data[-1], t)
    i, j = divmod(key, w)
    actual = live.calibrate(i + 1, public["x"][i][8])[j]
    flip = actual != public["y"][i][8][j]
    W = scores(data, states, method).reshape(-1, w, w)
    W[i, j] = scores(edited(data, key, not flip), states, method)[0]
    c = Cache(W, roots) if sparse else dense(W, roots)
    repair = tick()
    fresh = scores(edited(data, key, flip), states, method)[0]
    issued = tick()
    replace(c, i, j, fresh, sparse)
    written = tick()
    after = pick(c.values[-1, t])
    done = tick()
    if sparse:
        resident = c.footprint()
    else:
        resident = (
            sys.getsizeof(c)
            + sys.getsizeof(vars(c))
            + sys.getsizeof(c.values)
            + sys.getsizeof(c.weights)
            + c.weights.nbytes
        )
    confirmation = record["outputs"][method]
    own = confirmation["own"]
    assert (act, reply, result) == (own["action"], own["reply"], own["pick"])
    assert after == pick(confirmation["audit"][1]["q"])
    return {
        "encode": converted - start,
        "infer": fitted - converted,
        "construct": constructed - fitted,
        "select": selected - constructed,
        "probe": queried - selected,
        "publish": stop - queried,
        "request": stop - start,
        "edit": issued - repair,
        "propagate": written - issued,
        "read": done - written,
        "repair": done - repair,
        "resident": resident,
        "evidence": sum(a.nbytes for a in data) + roots.nbytes,
        "result": result,
        "after": after,
        "action": act,
        "reply": reply,
    }


def main():
    records = []
    for tag in ("a", "b"):
        raw, _ = read(tag)
        for offset in (0, 256):
            for i in range(offset, offset + 32):
                rec = raw["cases"][i]
                h = rec["hidden"]
                cur = np.array(h["cur"])
                l, w = cur.shape
                names = np.array(
                    [
                        f"f{raw['seed']}_{int(offset > 0)}_{i - offset}_{a}"
                        for a in h["names"]
                    ]
                ).reshape(l + 1, w)
                records.append((tag, i, rec, raw["states"], Service(cur, names)))
        del raw
    gc.collect()
    for idx in (0, 32):
        for m, b in VARIANTS:
            sample(*records[idx][2:4], m, b, records[idx][4])
    gc.disable()
    rows = []
    for rep in range(3):
        for pos, (tag, i, rec, states, svc) in enumerate(records):
            for j in range(len(VARIANTS)):
                m, b = VARIANTS[(rep * 2 + pos + j) % len(VARIANTS)]
                times = sample(rec, states, m, b, svc)
                rows.append(
                    {
                        "rep": rep,
                        "tag": tag,
                        "idx": i,
                        "method": m,
                        "backend": b,
                        **times,
                    }
                )
    gc.enable()
    print(json.dumps(rows, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
