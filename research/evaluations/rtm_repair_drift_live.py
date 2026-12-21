"""R6560/61. Live, paired and reversible writes for all three ablations."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_repair_drift_run as core
import torch

old = core.old
io = core.io
PINS = core.PINS
REG = "172369ff9605492d999b9aceee8f9642b7677fbd"


def specimens(family, tickets, part, observed, weight):
    ids = []
    values = []
    for f in range(6):
        row = int(np.flatnonzero(family == f)[0])
        for j, representation in enumerate(part):
            x = representation[observed] * weight[..., None]
            valid = (tickets == row) & (abs(x.sum(-1)) > 0).all(-1)
            p, t = np.argwhere(valid)[0]
            ids.append((j, row, p, t))
            values.append(x[p, t])
    return np.array(ids), torch.from_numpy(np.stack(values))


@torch.no_grad()
def run(name, model, root, out):
    start = perf_counter()
    torch.set_num_threads(4)
    n = core.src.MODELS[name]
    j = n - 6533
    dest = core.src.path(out, n + 27, "live-" + name)
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)

    def load(k, label):
        return io.load(
            root / f"rtm-autoresearch-{k}-prefix-repair-{label}.json", PINS[k]
        )

    a = load(6532, "drift-data")
    current = load(n, "drift-" + name)
    prior = load(6517 + j, "equivariant-apply-" + name)
    z = load(6536, "drift-trust")
    arms = load(6552, "drift-channels")["arms"]
    weight = load(6546, "drift-belief")["weight"][j, 0, 2, 0]
    ids, parts = specimens(
        a["family"], z["ticket"][0], arms, z["observed"][2, 0], weight
    )
    ix = ids[:, 1]
    net, tok, rev, _mapped = old.cap.read.reader(name, model, out)
    meta = json.loads(core.src.path(root, n, name).read_text())
    if (
        net.training
        or any(p.requires_grad for p in net.parameters())
        or rev != meta["revision"]
    ):
        raise ValueError("Wrong model")
    held, te = old.build(a, current, False)
    slot = old.old.adapter.TwoWrites(
        net, name, {k: v[ix] for k, v in held.items()}, meta
    )
    base = old.balance(torch.from_numpy(held["logits"]).double())[ix]
    features = core.prev.route(
        (te / torch.from_numpy(prior["scale"])).clamp(-3, 3), z["gate"][j]
    )[ix]
    order = np.arange(len(ix) * 2) % 2
    rows = np.arange(len(ix)).repeat(2)
    outputs = []
    for s, matrix in enumerate(torch.from_numpy(prior["joint_matrix"])):

        def execute(x, matrix=matrix):
            delta = old.bounded(core.extended(features, x, base, True) @ matrix)
            h, logits = slot.read(old.write(slot, delta))
            return h, logits, delta

        h, y, d = execute(parts)
        changed = []
        for k in range(2):
            altered = parts.clone()
            altered[:, k] *= -1
            wrong, wy, _ = execute(altered)
            altered[:, k] *= -1
            rh, ry, _ = execute(altered)
            if not torch.equal(h, rh) or not torch.equal(y, ry):
                raise ArithmeticError("Restoration mismatch")
            changed.append(
                np.stack(
                    [
                        abs(b - c).reshape(len(ix), -1).amax(-1).numpy()
                        for b, c in ((h, wrong), (y, wy))
                    ],
                    -1,
                )
            )
        live = np.full((len(ix), 2, 2), np.nan)
        for batch, tokens in old.cap.read.batches(tok, a["current"][ix[rows], order]):

            def inject(module, args, batch=batch, d=d):
                x = args[0].clone()
                x[:, -1] += (
                    0.1
                    * x[:, -1].norm(dim=-1, keepdim=True)
                    * slot.order[order[batch], None]
                    * d[rows[batch]]
                )
                return (x, *args[1:])

            with net.model.language_model.layers[-1].mlp.register_forward_pre_hook(
                inject
            ):
                answer = net(
                    input_ids=tokens, use_cache=False, logits_to_keep=1
                ).logits[:, -1, slot.ids]
                live[rows[batch], order[batch]] = answer.numpy()
        np.testing.assert_allclose(live, y.numpy(), rtol=0, atol=0.001)
        outputs.append(
            {"live": live, "cached": y.numpy(), "changed": np.stack(changed, 1)}
        )
        print("live", s, len(rows), abs(live - y.numpy()).max(), flush=True)
    io.save(
        dest,
        {
            "run": n + 27,
            "registration": REG,
            "sources": [PINS[k] for k in (6517 + j, 6532, n, 6536, 6546, 6552)],
            "name": name,
            "revision": rev,
            "seconds": perf_counter() - start,
            "layout": "Specimen IDs: arm, ticket, path and time under strong scenario, population zero. Both displayed orders, live and cached logits. Max hidden/logit response to each single-source perturbation. Restoration checked by tensor equality.",
        },
        {"ids": ids, **{k: np.stack([r[k] for r in outputs]) for k in outputs[0]}},
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(x) for x in sys.argv[2:]))
