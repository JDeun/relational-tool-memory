"""COUGAR. Correct a single head with stored projections and no token replay."""

import json
import sys
from collections import Counter
from pathlib import Path

import rtm_repair_memodaydory_lion as l
import torch

TOL = 1e-9
PHASES = ("edited", "revoked", "reapplied")


def projected_state(w, values):
    retained = torch.zeros_like(w[:, 0])
    for gain, value in zip(l.cumulative(w).T, values.T, strict=True):
        retained = retained + gain * (value - retained)
    return retained


def patch(net, prev, values, weights, fast):
    # The first key was a unit basis vector. Changing row zero, column zero
    # at the end suffices because no other row reads that head's value.
    st = prev.cache.state.clone()
    st[:, 0, 0, 0] = (l.direct_sum if fast else projected_state)(weights, values)
    current = prev.cache._replace(state=st)
    hidden = l.g.emit(
        net,
        4,
        prev.section,
        net.norm(prev.section) * net.w["model.layers.0.norm.weight"],
        prev.query,
        current.state,
        Counter(),
    )
    return prev._replace(hidden=hidden, cache=current)


def differences(a, b):
    if a.shape != b.shape or not bool(torch.isfinite(a - b).all()):
        raise ArithmeticError("invalid states")
    return float((a - b).abs().max())


def scores(result, net, coef):
    return {
        "hidden": l.m.predict(result.hidden, coef),
        "slot": result.cache.state[:, 0, 0, 0],
        "fp64": l.extract(net, result),
        "bf16": l.extract(net, result, True),
    }


def comparison(a, b, net, coef):
    x = scores(a, net, coef)
    y = scores(b, net, coef)
    errors = {
        "state": differences(a.cache.state, b.cache.state),
        "tail": differences(a.cache.tail, b.cache.tail),
        "hidden": differences(a.hidden, b.hidden),
        "score": differences(x["hidden"], y["hidden"]),
    }
    return {
        "max_abs": errors,
        "within": max(errors.values()) <= TOL,
        "signs": {k: int(((x[k] > 0) != (y[k] > 0)).sum()) for k in x},
    }


def audit(netstack, tr, edit, fitted, seed, source):
    net = netstack.nets[-1]
    x = l.events(netstack, tr.ids)
    local = x["local"]
    values = l.projected(x[source], fitted["coefs"][seed][source])
    row = fitted["nets"][seed][source + "_soft_hidden"]
    coef = row["coef"]
    current = l.forward(netstack, local, values, tr.weights)
    start = l.m.encode(l.m.predict(current.hidden, coef))
    if start != row["codes"]:
        raise ArithmeticError("stored decision mismatch")
    stale = current
    direct = current
    ordered = current
    phases = {}
    for mode, frame in zip(PHASES, (edit, tr, edit), strict=True):
        other = l.events(netstack, frame.ids)
        copied = l.projected(other[source], fitted["coefs"][seed][source])
        ref = l.forward(netstack, other["local"], copied, frame.weights)
        ordered = patch(net, ordered, values, frame.weights, False)
        direct = patch(net, direct, values, frame.weights, True)
        phases[mode] = {
            "ordered": comparison(ordered, ref, net, coef),
            "direct": comparison(direct, ref, net, coef),
            "stale": comparison(stale, ref, net, coef),
        }
    return phases


@torch.no_grad()
def evaluate(data, fitted):
    tr = l.batch(data)
    edit = l.batch(data, edit=True)
    if not torch.equal(tr.ids, edit.ids):
        raise ValueError("inputs changed")
    output = {}
    for seed in l.SEEDS:
        stack = l.m.t.make(seed)
        output[str(seed)] = {
            src: audit(stack, tr, edit, fitted, str(seed), src) for src in l.SOURCES
        }
    return {"tol": TOL, "rows": len(tr.ids), "nets": output}


if __name__ == "__main__":
    l.m.t.setup()
    print(
        json.dumps(
            evaluate(*(json.loads(Path(p).read_text()) for p in sys.argv[1:])),
            sort_keys=True,
            allow_nan=False,
            separators=(",", ":"),
        )
    )
