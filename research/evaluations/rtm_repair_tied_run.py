"""R6568/69. Paired training of separate, tied product and pooled writes."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_repair_drift_run as reuse
import rtm_repair_equivariant_run as prev
import rtm_repair_tied_capture as src
import rtm_repair_tied_fusion as fusion
import torch

old = prev.old
PINS = prev.PINS
io = prev.io


def run(name, model, root, out):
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

    j = n - 6564
    a = load(6563, "tied-data")
    trace = load(6567, "tied-trust")
    earlier = load(6428, "priority-data")
    dev_data = load(6394, "focus-data")
    extra = load(6429 + j, "priority-" + name)
    z = load(6516, "equivariant-sample")
    v = load(6412, "reweight-channel")
    dev = load(6294 + j, "scope-" + name)
    legacy = load(6517 + j, "equivariant-apply-" + name)
    weights = load(6465, "routing-probe")
    current = load(n, "tied-" + name)
    meta = json.loads(src.path(root, n, name).read_text())
    former = json.loads(
        (
            root / f"rtm-autoresearch-{6294 + j}-prefix-repair-scope-{name}.json"
        ).read_text()
    )
    net, tok, rev, mapped = old.cap.read.reader(name, model, out)
    if (
        net.training
        or any(p.requires_grad for p in net.parameters())
        or rev != meta["revision"]
        or rev != former["revision"]
        or meta["question"] != former["question"]
    ):
        raise ValueError("Wrong revision")
    versions = [p._version for p in net.parameters()]
    train, tr = old.build(dev_data, dev, True)
    more, mf = old.build(earlier, extra, False)
    held, te = old.build(a, current, False)
    scale = torch.from_numpy(legacy["scale"])
    np.testing.assert_allclose(
        tr.numpy(), legacy["devFeatures"][:96], atol=1e-10, rtol=0
    )
    train = {k: np.concatenate([x, more[k]]) for k, x in train.items()}
    tr = torch.cat([tr, mf])
    if len(tr) != len(z["labels"]):
        raise ValueError("Wrong ticket count")

    def reader(data):
        def read(ix):
            return old.old.adapter.TwoWrites(
                net, name, {k: v[ix] for k, v in data.items()}, meta
            )

        return read

    general = old.old.adapter.TwoWrites(
        net,
        name,
        {
            k: current[k][-48:].reshape(24, 2, current[k].shape[-1])
            for k in old.old.FIELDS
        },
        meta,
    )
    raw, test = [
        old.balance(torch.from_numpy(r["logits"]).double()) for r in (train, held)
    ]
    dim = held["mlpInput"].shape[-1]
    np.testing.assert_allclose(tr.numpy(), legacy["devFeatures"], atol=1e-10, rtol=0)
    params = {
        k.removeprefix("joint_"): u for k, u in legacy.items() if k.startswith("joint_")
    }
    weight = trace["weight"][j]
    bank, order = reuse.gather(
        v["part"], trace["ticket"], trace["observed"], weight[None]
    )
    results = {}
    details = {}
    cost = {}
    for i, label in enumerate(fusion.ARMS):
        encode = fusion.encoder(i)
        train_features = fusion.focus(
            (tr / scale).clamp(-3, 3), weights["train_" + name], i % 2
        )
        held_features = fusion.focus((te / scale).clamp(-3, 3), trace["gate"][j], i % 2)
        logs = []
        checks = []
        for s, seed in enumerate(prev.SEEDS):
            if i == 0:
                matrix, heads = prev.loaded(params, s)
                record = {
                    k: u[s]
                    for k, u in params.items()
                    if k.startswith("ext") or k == "matrix"
                }
                elapsed = 0.0
            else:
                matrix, heads, record, elapsed = prev.fit(
                    seed,
                    reader(train),
                    train_features,
                    raw,
                    v,
                    z,
                    s,
                    dim,
                    True,
                    True,
                    encode=encode,
                )
            print("fit", label, seed, elapsed, flush=True)
            log, check = reuse.evaluate(
                net,
                tok,
                reader(held),
                a,
                held_features,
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
            checks.append({"seed": seed, "fitSeconds": elapsed, **check})
            logs.append({**record, **log})
            print(name, label, checks[-1], flush=True)
        details[label] = checks
        results.update(
            {label + "_" + k: np.stack([r[k] for r in logs]) for k in logs[0]}
        )
        cost[label] = prev.prior.cost(net, dim, heads, inputs=len(matrix))
        cost[label].update(
            probeMAC=len(weights["coef_" + name]) - 1,
            probeParams=len(weights["coef_" + name]),
        )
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
            "sources": [
                PINS[k]
                for k in (
                    6294 + j,
                    6394,
                    6412,
                    6428,
                    6429 + j,
                    6465,
                    6516,
                    6517 + j,
                    6563,
                    n,
                    6567,
                )
            ],
            "layout": "Six arm prefixes. The original separate write and readers reuse R6517/18 joint weights. Each margin array follows seed, scenario, population, path, time. Hidden state and end-to-end checks are diagnostics only.",
        },
        {
            "features": te.numpy(),
            "base": test.numpy(),
            "scale": scale.numpy(),
            **results,
        },
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(x) for x in sys.argv[2:]))
