"""R6625/26. Replay the same acquired histories on both new questions."""

import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_repair_drift_run as reuse
import rtm_repair_equivariant_run as prev
import rtm_repair_span_capture as src
import rtm_repair_tied_fusion as fusion
import torch

old = prev.old
PINS = prev.PINS
io = prev.io


def trace_digest(trace):
    h = hashlib.sha256()
    for k in ("gate", "weight", "ticket", "observed"):
        x = np.ascontiguousarray(trace[k])
        h.update(str((k, x.shape, x.dtype.str)).encode())
        h.update(x.tobytes())
    return h.hexdigest()


def run(name, model, root, out):
    t = perf_counter()
    torch.set_num_threads(4)
    n = src.MODELS[name]
    dest = src.path(out, n + 5, "apply-" + name)
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)

    def load(k, label):
        return io.load(
            root / f"rtm-autoresearch-{k}-prefix-repair-{label}.json", PINS[k]
        )

    j = n - 6620
    dataset = load(6619, "span-data")
    fit = load(6465, "routing-probe")
    both = load(6591, "replica-trust")
    trace = {
        k: both[k][j] if k in ("gate", "weight") else both[k]
        for k in ("gate", "weight", "ticket", "observed")
    }
    take = [2, 4, 5, 6]
    v = load(6412, "reweight-channel")
    legacy = load(6568 + j, "tied-apply-" + name)
    packet = load(n, "span-" + name)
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
    results, details, cost = {}, {}, {}
    label = "productSoft"
    for role in ("action", "literal"):
        a = {
            **dataset,
            "current": dataset["literal" if role == "literal" else "current"],
        }
        current = {}
        for key in (*old.old.FIELDS, "middle"):
            first = packet[key][:96] if role == "action" else packet["literal_" + key]
            current[key] = np.concatenate([first, packet[key][96:]])
        gate = prev.probe.predict(
            prev.probe.design(current, False), fit["coef_" + name]
        )
        q = (1 + np.tanh(0.5 * gate.clip(-3, 3))) / 2
        held, te = old.build(a, current, False)

        def read(ix, held=held):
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
        test = old.balance(torch.from_numpy(held["logits"]).double())
        scale = torch.from_numpy(legacy["scale"])
        weight = trace["weight"][take]
        bank, order = reuse.gather(
            v["part"], trace["ticket"][take], trace["observed"][take], weight[None]
        )
        results.update(
            {
                role + "_" + k: w
                for k, w in {
                    "gate": gate,
                    "q": q,
                    "features": te.numpy(),
                    "base": test.numpy(),
                    "scale": scale.numpy(),
                }.items()
            }
        )
        print("role", role, flush=True)
        i = fusion.ARMS.index(label)
        encode = fusion.encoder(i)
        features = fusion.focus((te / scale).clamp(-3, 3), gate, i % 2)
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
            )
            log["margin"] = log["margin"].reshape(-1)[order].reshape(weight.shape[:-1])
            log["external"] = (
                log["external"].reshape(2, -1)[:, order].reshape(2, *weight.shape[:-1])
            )
            checks.append({"seed": seed, **check})
            logs.append({**log, "matrix": matrix.numpy()})
            print(name, label, checks[-1], flush=True)
        details[role] = checks
        results.update(
            {role + "_" + k: np.stack([r[k] for r in logs]) for k in logs[0]}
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
            "run": n + 5,
            "registration": src.REG,
            "name": name,
            "revision": rev,
            "mapped": mapped,
            "seconds": perf_counter() - t,
            "details": details,
            "cost": cost,
            "traceDigest": trace_digest(trace),
            "sources": [PINS[k] for k in (6412, 6465, 6568 + j, 6591, 6619, n)],
            "conditions": take,
            "layout": "Same historical acquisitions. Compute role-specific relevance, features, write, off and direct readers. Both general controls use sampled forced deltas. Reorder ordinary displays before evaluation.",
        },
        {
            "display": order_general,
            **results,
        },
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(x) for x in sys.argv[2:]))
