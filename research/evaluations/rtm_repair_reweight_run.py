"""R6416/17. Frozen post-write responses to continuously updated episode trust."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_repair_focus_run as trained
import rtm_repair_reweight_capture as src
import torch

old = trained.old
io = trained.io
PINS = trained.PINS
STEP = 768


def replay_indices(v):
    # Include both signs, both channels, and an actual branch for each replay.
    parts = v["part"]
    use = np.flatnonzero((np.abs(parts).min(-1) > 0.05) & (parts.sum(-1) > 0.1))
    return use[np.linspace(0, len(use) - 1, 3, dtype=int)]


def correction(v, offset):
    rows = np.arange(128) * 30 + offset
    count = 25 if offset % 2 else 7
    policy = v["pick32"][count, 1, rows]
    act = policy.argmax(-1)
    codes = v["map32"][count, 1, rows, act]
    if (codes < 0).any():
        raise ValueError("Unreachable replay")
    return codes


@torch.no_grad()
def run_one(net, tok, name, j, a, v, u, meta, held, features, general):
    start = perf_counter()
    matrix = torch.from_numpy(u["matrix"][j, 0])
    parts = torch.from_numpy(v["part"])
    base = old.balance(torch.from_numpy(held["logits"]).double())
    markers = replay_indices(v)
    gap = ratio = 0.0
    output = []
    changes = []
    samples = []
    sample_logits = []
    for i in range(48):
        slot = old.old.adapter.TwoWrites(
            net, name, {k: t[i : i + 1] for k, t in held.items()}, meta
        )

        def write(values, slot=slot, i=i):
            x = trained.extended(features[i], values, base[i])
            delta = old.bounded(x @ matrix)
            inputs = old.write(slot, delta[:, None, :])
            h, y = slot.read(inputs)
            return h, y[:, 0], delta, inputs

        gap = max(gap, float((slot.read(slot.x)[1] - slot.raw).abs().max()))
        by_part = []
        for batch in torch.split(parts, STEP):
            h, y, _, inputs = write(batch)
            ratio = max(
                ratio, float(((inputs - slot.x).norm(dim=-1) / slot.norm).max())
            )
            if not torch.isfinite(y).all() or not torch.isfinite(h).all():
                raise ValueError("Nonfinite output")
            by_part.append(old.balance(y))
        margin = torch.cat(by_part)
        output.append(margin)
        _, y, delta, _ = write(parts[markers])
        if float((old.balance(y) - margin[markers]).abs().max()) > 0.001:
            raise ValueError("Chunk mismatch")
        sample_logits.append(y)
        samples.append(delta)
        if i % 8 == 0:
            codes = correction(v, i // 8)
            receipt = np.arange(len(codes)) % 2

            def lookup(bit, codes=codes, write=write):
                return write(parts[codes[np.arange(len(codes)), bit]])[:2]

            before, by = lookup(receipt)
            receipt ^= 1
            wrong, wy = lookup(receipt)
            receipt ^= 1
            again, ay = lookup(receipt)
            if not torch.equal(before, again) or not torch.equal(by, ay):
                raise ArithmeticError("Correction failure")
            changes.append(
                [float((wrong - before).abs().max()), float((wy - by).abs().max())]
            )
        if i % 12 == 11:
            print(name, j, i + 1, round(perf_counter() - start, 2), flush=True)
    if gap > 0.001 or ratio > 0.10001 or np.min(changes) <= 0:
        raise ValueError("Bounds, inactive path or correction")
    logits = torch.stack(sample_logits).numpy()
    delta = torch.stack(samples)
    live = old.live(net, tok, slot, a["current"], a["family"], delta, logits)
    control = old.old.general.measure(
        general.raw.numpy(),
        general.read(general.x)[1].numpy(),
        general.read(old.write(general, delta[:24, 1]))[1].numpy(),
    )
    if control["flipCount"][1] or control["maxLogit"][1] > 0.001:
        raise ValueError("Inactive path changed")
    return {
        "margin": torch.stack(output).numpy(),
        "sample": logits,
        "repair": np.array(changes),
        **{"ordinary_" + k: w for k, w in control.items()},
    }, {
        "seed": trained.SEEDS[j],
        "live": live,
        "gap": gap,
        "ratio": ratio,
        "seconds": perf_counter() - start,
    }


def run(name, model, root, out):
    torch.set_num_threads(4)
    start = perf_counter()
    n = src.MODELS[name]
    dest = src.path(out, n + 2, "apply-" + name)
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    a = io.load(src.path(root, 6413, "data"), PINS[6413])
    v = io.load(src.path(root, 6412, "channel"), PINS[6412])
    current = io.load(src.path(root, n, name), PINS[n])
    meta = json.loads(src.path(root, n, name).read_text())
    legacy = trained.src.path(root, n - 16, "apply-" + name)
    u = io.load(legacy, PINS[n - 16])
    prior = json.loads(legacy.read_text())
    if (
        tuple(row["seed"] for row in prior["details"]) != trained.SEEDS
        or prior["reads"][0] != "post"
    ):
        raise ValueError("Wrong matrices")
    net, tok, rev, mapped = old.cap.read.reader(name, model, out)
    if (
        net.training
        or any(p.requires_grad for p in net.parameters())
        or rev != meta["revision"]
        or rev != prior["revision"]
    ):
        raise ValueError("Changed backbone")
    versions = [p._version for p in net.parameters()]
    held, features = old.build(a, current, False)
    scaled = (features / torch.from_numpy(u["scale"])).clamp(-3, 3)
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
        row, info = run_one(net, tok, name, j, a, v, u, meta, held, scaled, general)
        rows.append(row)
        checks.append(info)
        print(name, info, flush=True)
    if versions != [p._version for p in net.parameters()]:
        raise ValueError("Changed weights")
    io.save(
        dest,
        {
            "run": n + 2,
            "registration": src.REG,
            "name": name,
            "sources": [PINS[k] for k in (n - 16, 6412, 6413, n)],
            "details": checks,
            "revision": rev,
            "mapped": mapped,
            "seconds": perf_counter() - start,
            "chunk": STEP,
            "layout": "Frozen post-write margins by seed, ticket, unique channel. Three mixed channel logit samples. Each of six replay tickets checks 128 branches of the fully continuous 32-history arm.",
        },
        {
            "features": features.numpy(),
            "base": old.balance(torch.from_numpy(held["logits"]).double()).numpy(),
            "markers": replay_indices(v),
            **{k: np.stack([r[k] for r in rows]) for k in rows[0]},
        },
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(x) for x in sys.argv[2:]))
