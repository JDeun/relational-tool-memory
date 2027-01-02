"""R6342/43. Remove the midpoint feature before combining memory writes."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_repair_follow_capture as source
import torch
from rtm_prefix_locks import PINS
from rtm_repair_follow_run import restore
from rtm_repair_offset_run import ARMS, SEEDS, build, cap, evaluate, io, old

REG = "17789bb104a337977e551efbddde30e8464c727f"


def path(root, n, label):
    return root / f"rtm-autoresearch-{n}-prefix-repair-midpoint-{label}.json"


def center(test):
    raw, mean, gap, direction, _, _ = test.unbind(-1)
    zero = torch.zeros_like(raw)
    return torch.stack(
        [raw - mean, zero, zero, direction, (raw - mean) * gap, zero], -1
    )


def run(name, model, root, out):
    started = perf_counter()
    torch.set_num_threads(4)
    n = source.MODELS[name]
    dest = path(out, n + 13, "apply-" + name)
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)

    def load(k, tag):
        return io.load(root / f"rtm-autoresearch-{k}-prefix-repair-{tag}.json", PINS[k])

    a = load(6328, "follow-data")
    previous = load(n - 22, "offset-apply-" + name)
    current = load(n, "follow-" + name)
    base = load(n - 66, "credit-" + name)
    b = load(6274, "stream-train")
    meta = json.loads(source.path(root, n, name).read_text())
    oldmeta = json.loads(
        (
            root / f"rtm-autoresearch-{n - 24}-prefix-repair-offset-{name}.json"
        ).read_text()
    )
    net, tok, rev, mapped = cap.read.reader(name, model, out)
    if (
        net.training
        or any(p.requires_grad for p in net.parameters())
        or rev != meta["revision"]
        or rev != oldmeta["revision"]
        or meta["question"] != oldmeta["question"]
    ):
        raise ValueError("Wrong revision or tokenizer")
    versions = [p._version for p in net.parameters()]
    held, test, sign = build(a, current, False)
    scale = torch.from_numpy(previous["scale"])
    centered = center(test)
    general = old.adapter.TwoWrites(
        net,
        name,
        {k: current[k][-48:].reshape(24, 2, current[k].shape[-1]) for k in old.FIELDS},
        meta,
    )

    def reader(data):
        def read(ix):
            return old.adapter.TwoWrites(
                net, name, {k: v[ix] for k, v in data.items()}, meta
            )

        return read

    params = []
    stats = []
    for j, seed in enumerate(SEEDS):
        trust = torch.from_numpy(b["probability"][j, 0])
        matrix, external = restore(previous, j)
        log, check = evaluate(
            net,
            tok,
            a,
            reader(held),
            general,
            test[:, 0, 0] / scale[0, 0],
            (centered / scale).clamp(-3, 3),
            sign,
            trust,
            matrix,
            external,
            torch.from_numpy(base["directions"][j]),
            (3, 60)[j],
        )
        params.append(log)
        stats.append({"seed": seed, **check})
        print(name, stats[-1], perf_counter() - started, flush=True)
    if versions != [p._version for p in net.parameters()]:
        raise ValueError("Changed weights")
    io.save(
        dest,
        {
            "run": n + 13,
            "name": name,
            "registration": REG,
            "seconds": perf_counter() - started,
            "revision": rev,
            "mapped": mapped,
            "details": stats,
            "arms": ARMS,
            "sources": [PINS[k] for k in (6328, n - 24, n - 22, n, n - 66, 6274)],
            "layout": "Internal logits by seed, arm, held report, linkage, history, display, A/B. External logits by seed, linear or tanh, report, linkage and history. Snapshot at the indicated history and hidden outputs every eighth report. Frozen R6307 or R6308 parameters with centered features. Arm prior is deliberately unchanged.",
        },
        {
            "devFeatures": previous["devFeatures"],
            "features": test.numpy(),
            "centered": centered.numpy(),
            "devLink": previous["devLink"],
            "link": sign.numpy(),
            "scale": scale.numpy(),
            **{k: np.stack([p[k] for p in params]) for k in params[0]},
        },
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(arg) for arg in sys.argv[2:]))
