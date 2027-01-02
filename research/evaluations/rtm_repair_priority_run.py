"""R6431/32. Apply the same two frozen matrices to the explicit-priority prompts."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_repair_priority_capture as src
import rtm_repair_reweight_run as reference
import torch

old = reference.old
io = reference.io
PINS = reference.PINS


def neutral_inputs(data, x):
    # The earlier extractor takes exactly 48 ticket slots. Use a view of the
    # six unique anchors in ticket order and only project each family once.
    first = np.array([np.flatnonzero(data["family"] == i)[0] for i in range(6)])
    ix = (2 * data["family"][:, None] + np.arange(2)).ravel()
    rows = np.r_[240 + ix, np.arange(96, 144), 252 + ix]
    held, features = old.build(data, {k: v[rows] for k, v in x.items()}, False)
    np.testing.assert_array_equal(
        features.numpy(), features[first][data["family"]].numpy()
    )
    return {k: v[first] for k, v in held.items()}, features[first]


@torch.no_grad()
def neutral(net, name, meta, held, features, parts, matrix):
    start = perf_counter()
    base = old.balance(torch.from_numpy(held["logits"]).double())
    scores = []
    for i in range(6):
        slot = old.old.adapter.TwoWrites(
            net, name, {k: v[i : i + 1] for k, v in held.items()}, meta
        )
        margins = []
        for batch in torch.split(parts, reference.STEP):
            x = reference.trained.extended(features[i], batch, base[i])
            delta = old.bounded(x @ matrix)
            inputs = old.write(slot, delta[:, None, :])
            ratio = (inputs - slot.x).norm(dim=-1) / slot.norm
            if ratio.max() > 0.10001:
                raise ArithmeticError("Neutral write bound")
            h, y = slot.read(inputs)
            if not torch.isfinite(h).all() or not torch.isfinite(y).all():
                raise ArithmeticError("Invalid neutral read")
            margins.append(old.balance(y[:, 0]))
        scores.append(torch.cat(margins))
    return torch.stack(scores).numpy(), perf_counter() - start


def run(name, model, root, out):
    torch.set_num_threads(4)
    start = perf_counter()
    n = src.MODELS[name]
    dest = src.path(out, n + 2, "apply-" + name)
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    a = io.load(src.path(root, 6428, "data"), PINS[6428])
    v = io.load(reference.src.path(root, 6412, "channel"), PINS[6412])
    current = io.load(src.path(root, n, name), PINS[n])
    meta = json.loads(src.path(root, n, name).read_text())
    legacy = reference.trained.src.path(root, n - 31, "apply-" + name)
    u = io.load(legacy, PINS[n - 31])
    prior = json.loads(legacy.read_text())
    if (
        tuple(d["seed"] for d in prior["details"]) != reference.trained.SEEDS
        or prior["reads"][0] != "post"
    ):
        raise ValueError("Seed mismatch")
    net, tok, rev, mapped = old.cap.read.reader(name, model, out)
    if (
        net.training
        or any(p.requires_grad for p in net.parameters())
        or rev != meta["revision"]
        or rev != prior["revision"]
    ):
        raise ValueError("Unexpected revision")
    versions = [p._version for p in net.parameters()]
    held, features = old.build(a, current, False)
    anchor, other = neutral_inputs(a, current)
    scale = torch.from_numpy(u["scale"])
    general = old.old.adapter.TwoWrites(
        net,
        name,
        {
            k: current[k][-48:].reshape(24, 2, current[k].shape[-1])
            for k in old.old.FIELDS
        },
        meta,
    )
    rows = []
    checks = []
    for j in range(2):
        result, stats = reference.run_one(
            net,
            tok,
            name,
            j,
            a,
            v,
            u,
            meta,
            held,
            (features / scale).clamp(-3, 3),
            general,
        )
        result["neutral"], stats["neutralSeconds"] = neutral(
            net,
            name,
            meta,
            anchor,
            (other / scale).clamp(-3, 3),
            torch.from_numpy(v["part"]),
            torch.from_numpy(u["matrix"][j, 0]),
        )
        rows.append(result)
        checks.append(stats)
        print(name, stats, flush=True)
    if versions != [p._version for p in net.parameters()]:
        raise ValueError("Changed weights")

    def raw(packet):
        return old.balance(torch.from_numpy(packet["logits"]).double()).numpy()

    io.save(
        dest,
        {
            "run": n + 2,
            "registration": src.REG,
            "name": name,
            "sources": [PINS[k] for k in (n - 31, 6412, 6428, n)],
            "details": checks,
            "revision": rev,
            "mapped": mapped,
            "seconds": perf_counter() - start,
            "chunk": reference.STEP,
            "layout": "R6416/17 format with additional neutral wording. Each neutral margin is evaluated separately by family and channel. Its result can only be reused for the identical pair of channel values.",
        },
        {
            "features": features.numpy(),
            "base": raw(held),
            "markers": reference.replay_indices(v),
            "neutralFeatures": other.numpy(),
            "neutralBase": raw(anchor),
            **{k: np.stack([r[k] for r in rows]) for k in rows[0]},
        },
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(x) for x in sys.argv[2:]))
