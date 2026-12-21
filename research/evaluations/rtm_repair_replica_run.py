"""R6592/93. Independent frozen three-write replication, including irrelevant requests."""

import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_repair_drift_run as reuse
import rtm_repair_equivariant_run as prev
import rtm_repair_replica_capture as src
import rtm_repair_tied_fusion as fusion
import torch

old = prev.old
PINS = prev.PINS
io = prev.io
ARMS = ("separate", "product", "productSoft")


def trace_digest(trace):
    h = hashlib.sha256()
    for k in ("gate", "weight", "ticket", "observed"):
        x = np.ascontiguousarray(trace[k])
        h.update(str((k, x.shape, x.dtype.str)).encode())
        h.update(x.tobytes())
    return h.hexdigest()


def run(name, model, root, out, single=None):
    t = perf_counter()
    torch.set_num_threads(4)
    n = src.MODELS[name]
    dest = src.path(out, n + 4, "apply-" + name)
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)

    def load(k, label):
        return io.load(
            root / f"rtm-autoresearch-{k}-prefix-repair-{label}.json", PINS[k]
        )

    j = n - 6588
    a = load(6587, "replica-data")
    if single is not None:
        with np.load(single, allow_pickle=False) as src_trace:
            trace = dict(src_trace)
    else:
        both = load(6591, "replica-trust")
        trace = {
            k: both[k][j] if k in ("gate", "weight") else both[k]
            for k in ("gate", "weight", "ticket", "observed")
        }
    v = load(6412, "reweight-channel")
    legacy = load(6568 + j, "tied-apply-" + name)
    current = load(n, "replica-" + name)
    meta = json.loads(src.path(root, n, name).read_text())
    former = json.loads(
        (
            root / f"rtm-autoresearch-{6568 + j}-prefix-repair-tied-apply-{name}.json"
        ).read_text()
    )
    net, tok, rev, mapped = old.cap.read.reader(name, model, out)
    if (
        net.training
        or any(p.requires_grad for p in net.parameters())
        or rev != meta["revision"]
        or rev != former["revision"]
    ):
        raise ValueError("Wrong revision")
    versions = [p._version for p in net.parameters()]
    held, te = old.build(a, current, False)

    def read(ix):
        return old.old.adapter.TwoWrites(
            net, name, {k: v[ix] for k, v in held.items()}, meta
        )

    # The new ordinary prompts put the correct option first in their canonical
    # order. Restore the balanced display pattern used by general.measure.
    order_general = old.old.general.gold()
    general = old.old.adapter.TwoWrites(
        net,
        name,
        {
            k: current[k][-48:].reshape(24, 2, current[k].shape[-1])[
                np.arange(24)[:, None], order_general
            ]
            for k in old.old.FIELDS
        },
        meta,
    )
    literal = old.old.adapter.TwoWrites(
        net,
        name,
        {
            k: current["literal_" + k].reshape(48, 2, current[k].shape[-1])
            for k in old.old.FIELDS
        },
        meta,
    )
    test = old.balance(torch.from_numpy(held["logits"]).double())
    scale = torch.from_numpy(legacy["scale"])
    weight = trace["weight"]
    bank, order = reuse.gather(
        v["part"], trace["ticket"], trace["observed"], weight[None]
    )
    results = {}
    details = {}
    cost = {}
    for label in ARMS:
        i = fusion.ARMS.index(label)
        encode = fusion.encoder(i)
        features = fusion.focus((te / scale).clamp(-3, 3), trace["gate"], i % 2)
        params = {
            k.removeprefix(label + "_"): u
            for k, u in legacy.items()
            if k.startswith(label + "_")
        }
        logs = []
        checks = []
        for s, seed in enumerate(prev.SEEDS):
            matrix, heads = prev.loaded(params, s)
            print("apply", name, label, seed, tuple(bank.shape), flush=True)
            log, check = reuse.evaluate(
                net,
                tok,
                read,
                a,
                features,
                test,
                v,
                general,
                matrix,
                heads,
                bank,
                encode=encode,
                literal=literal,
            )
            log["margin"] = log["margin"].reshape(-1)[order].reshape(weight.shape[:-1])
            log["external"] = (
                log["external"].reshape(2, -1)[:, order].reshape(2, *weight.shape[:-1])
            )
            checks.append({"seed": seed, **check})
            logs.append({**log, "matrix": matrix.numpy()})
            print(name, label, checks[-1], flush=True)
        details[label] = checks
        results.update(
            {label + "_" + k: np.stack([r[k] for r in logs]) for k in logs[0]}
        )
        cost[label] = prev.prior.cost(net, matrix.shape[1], heads, inputs=len(matrix))
        cost[label].update(
            {k: former["cost"][label][k] for k in ("probeMAC", "probeParams")}
        )
        if cost[label] != former["cost"][label]:
            raise ValueError("Changed cost")
    if versions != [p._version for p in net.parameters()]:
        raise ValueError("Changed model")
    io.save(
        dest,
        {
            "run": n + 4,
            "registration": src.REG,
            "name": name,
            "revision": rev,
            "mapped": mapped,
            "seconds": perf_counter() - t,
            "details": details,
            "cost": cost,
            "traceDigest": trace_digest(trace),
            "sources": [PINS[k] for k in (6412, 6465, 6568 + j, 6587, n, 6590)],
            "layout": "Frozen R6568/69 weights, R6591 trace digest checked at pin time. Both controls include baseline, off and forced. Ordinary canonical displays reordered by saved index before writing. Literal prompts use the same delta per ticket.",
        },
        {
            "features": te.numpy(),
            "base": test.numpy(),
            "scale": scale.numpy(),
            "display": order_general,
            **results,
        },
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(x) for x in sys.argv[2:]))
