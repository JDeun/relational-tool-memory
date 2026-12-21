"""R6385/86. Frozen adapter transfer to new paired tickets and 32 causal rules."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_repair_cause_run as old
import torch

io = old.io
PINS = old.PINS
REG = "1d1a25f01d3b5e7cdaf310665f219d0945a40baf"
REPLAY = np.array([0, 1, 2])


def path(root, n, tag):
    return root / f"rtm-autoresearch-{n}-prefix-repair-transfer-{tag}.json"


@torch.no_grad()
def evaluate(net, tok, name, a, meta, u, z, held, features, general, j):
    matrix = torch.from_numpy(u["matrix"][j])
    parts = torch.from_numpy(z["part"])
    samples = []
    values = []
    restores = []
    gap = ratio = 0.0
    for i in range(48):
        slot = old.old.adapter.TwoWrites(
            net, name, {k: v[i : i + 1] for k, v in held.items()}, meta
        )

        def apply(parts, slot=slot, i=i):
            delta = old.bounded(old.bind(features[i], parts) @ matrix)
            x = old.write(slot, delta[:, None, :])
            h, y = slot.read(x)
            return delta, x, h, y

        delta, x, h, y = apply(parts)
        gap = max(gap, float((slot.read(slot.x)[1] - slot.raw).abs().max()))
        ratio = max(ratio, float(((x - slot.x).norm(dim=-1) / slot.norm).max()))
        if not torch.isfinite(y).all() or not torch.isfinite(h).all():
            raise ValueError("Nonfinite output")
        if i % 8 == 0:
            # Correct an inverted response, mapping through each possible action.
            context = np.arange(128) * 30 + (i // 8)
            act = np.arange(128) % 8
            receipt = (np.arange(128) // 8) % 2

            def lookup(bit, act=act, context=context):
                return apply(parts[z["index"][0, 1 + 2 * act + bit, context]])[2:]

            before, by = lookup(receipt)
            receipt ^= 1
            wrong, wy = lookup(receipt)
            receipt ^= 1
            again, ay = lookup(receipt)
            if not torch.equal(before, again) or not torch.equal(by, ay):
                raise ValueError("Receipt correction failed")
            restores.append(
                [float((wrong - before).abs().max()), float((wy - by).abs().max())]
            )
        samples.append(delta[REPLAY])
        values.append(y[:, 0])
    if gap > 0.001 or ratio > 0.10001 or np.min(restores) <= 0:
        raise ValueError("Inactive path, cap or correction", gap, ratio)
    logits = torch.stack(values).numpy()
    deltas = torch.stack(samples)
    error = old.live(
        net, tok, slot, a["current"], a["family"], deltas, logits[:, REPLAY]
    )
    control = old.old.general.measure(
        general.raw.numpy(),
        general.read(general.x)[1].numpy(),
        general.read(old.write(general, deltas[:24, 1]))[1].numpy(),
    )
    if control["flipCount"][1] or control["maxLogit"][1] > 0.001:
        raise ValueError("Inactive control")
    return {
        "logits": logits,
        "repair": np.array(restores),
        **{"ordinary_" + k: v for k, v in control.items()},
    }, {"seed": old.SEEDS[j], "live": error, "ratio": ratio, "gap": gap}


def run(name, model, root, out):
    started = perf_counter()
    torch.set_num_threads(4)
    n = old.source.MODELS[name]
    dest = path(out, n + 20, name)
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    a = io.load(path(root, 6384, "data"), PINS[6384])
    z = io.load(path(root, 6383, "channel"), PINS[6383])
    trained = old.source.path(root, n + 4, "apply-" + name)
    u = io.load(trained, PINS[n + 4])
    src = json.loads(trained.read_text())
    prior = old.source.path(root, n, name)
    io.load(prior, PINS[n])
    net, tok, rev, mapped = old.cap.read.reader(name, model, out)
    if (
        net.training
        or any(p.requires_grad for p in net.parameters())
        or rev != src["revision"]
        or tuple(s["seed"] for s in src["details"]) != old.SEEDS
    ):
        raise ValueError("Frozen revision or seeds changed")
    versions = [p._version for p in net.parameters()]
    prompts = np.concatenate(
        [a[k].ravel() for k in ("current", "past", "defer", "ordinary")]
    )
    meta, v = old.source.cap.capture(net, tok, name, prompts)
    if meta["question"] != json.loads(prior.read_text())["question"]:
        raise ValueError("Tokenizer or question changed")
    held, features = old.build(a, v, False)
    scaled = (features / torch.from_numpy(u["scale"])).clamp(-3, 3)
    general = old.old.adapter.TwoWrites(
        net,
        name,
        {k: v[k][-48:].reshape(24, 2, v[k].shape[-1]) for k in old.old.FIELDS},
        meta,
    )
    rows = []
    stats = []
    for j in range(2):
        raw, check = evaluate(net, tok, name, a, meta, u, z, held, scaled, general, j)
        stats.append(check)
        rows.append(raw)
        print(name, check, perf_counter() - started, flush=True)
    if versions != [p._version for p in net.parameters()]:
        raise ValueError("Weights changed")
    io.save(
        dest,
        {
            "run": n + 20,
            "name": name,
            "registration": REG,
            "seconds": perf_counter() - started,
            "revision": rev,
            "mapped": mapped,
            "details": stats,
            "sources": [PINS[k] for k in (n, n + 4, 6383, 6384)],
            **meta,
            "layout": "Original feature captures, unscaled features and final logits by frozen seed, report, unique channel pair, display and option. Repair reports maximum change under inversion before exact restoration on six reports with 128 contexts each.",
        },
        {
            "features": features.numpy(),
            **{"input_" + k: s for k, s in v.items()},
            **{k: np.stack([r[k] for r in rows]) for k in rows[0]},
        },
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(arg) for arg in sys.argv[2:]))
