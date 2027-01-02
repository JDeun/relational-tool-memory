"""R6695/96. Apply both forecast rules to identical internal writes and controls."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_repair_crossbody_run as cross
import torch

REG = "782f824b756dfbe448140b5f2b8c7454c5c5401f"
PINS = cross.PINS
io = cross.io
old = cross.old


def path(root, k, label):
    return root / f"rtm-autoresearch-{k}-prefix-repair-{label}.json"


def sealed(root, j, name):
    """Verify the chain of inputs even in a new run before timing pins are published."""
    cap = 6673 + j
    app = 6675 + j
    a = path(root, cap, "crossbody-" + name)
    b = path(root, app, "crossbody-apply-" + name)
    digest = io.sha(a)
    result = io.sha(b)
    first, second = [json.loads(p.read_text()) for p in (a, b)]
    expected = [
        PINS[i]
        for i in (6412, 6465, 6568 + j, 6620 + j, 6642, 6643 + j, 6645 + j, 6672)
    ]
    if (
        first["registration"] != cross.REG
        or second["registration"] != cross.REG
        or first["revision"] != second["revision"]
        or first["run"] != cap
        or second["run"] != app
        or first["name"] != name
        or second["name"] != name
        or first["sources"] != [PINS[6672], PINS[6620 + j]]
        or second["sources"] != [*expected, digest]
        or second["heads"] != list(cross.HEADS)
        or digest != PINS.get(cap, digest)
        or result != PINS.get(app, result)
    ):
        raise ValueError("Inconsistent model chain")
    return first, io.load(a, digest), io.load(b, result), [digest, result]


@torch.no_grad()
def paired(slot, features, base, hist, grad, readers, other):
    values = []
    times = []
    for s, (matrix, heads) in enumerate(readers):
        seeds = []
        log = []
        for bank in hist:
            x = cross.prior.encode(features, bank, base, True)
            empty = cross.prior.encode(features, torch.zeros_like(bank[0]), base, True)
            chunks = []
            for unit in x.split(128):
                v, time = cross.evaluate(
                    slot, base, unit, grad, matrix, heads, other[s], empty
                )
                chunks.append(v.reshape(7, 48, 128))
                log.append(time)
            seeds.append(np.concatenate(chunks, -1).reshape(7, 48, 4, 2, 32))
        values.append(np.stack(seeds))
        times.append(log)
    result = np.stack(values)
    for head in (0, 6):
        np.testing.assert_array_equal(result[:, 0, head], result[:, 1, head])
    if not np.isfinite(result).all():
        raise ValueError("Incomplete replay")
    return result, np.array(times)


def run(name, model, root, out):
    start = perf_counter()
    torch.set_num_threads(4)
    j = cross.cap.MODELS[name] - 6673
    n = 6695 + j
    dest = path(out, n, "retime-" + name)
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    meta, packet, u, sources = sealed(root, j, name)
    z = io.load(path(root, 6694, "retime-evidence"), PINS[6694])
    raw = path(root, 6645 + j, "guard-apply-" + name)
    dev = io.load(raw, PINS[6645 + j])
    a = io.load(path(root, 6672, "crossbody-data"), PINS[6672])
    hist = torch.from_numpy(z["history"]).reshape(2, 48, 256, 2, 2).transpose(1, 2)
    net, tok, rev, mapped = cross.cap.cap.read.reader(name, model, out)
    if (
        net.training
        or any(p.requires_grad for p in net.parameters())
        or rev != meta["revision"]
        or rev != json.loads(raw.read_text())["revision"]
    ):
        raise ValueError("Invalid model")
    versions = [p._version for p in net.parameters()]
    readers = [cross.prior.prev.loaded(dev, i) for i in range(2)]
    other = torch.from_numpy(u["tangentMatrix"])
    times = []
    rows = []
    checks = []
    for i in range(28, 36):
        s, r = divmod(i, 2)
        held = {
            k: packet[k][96 * i : 96 * (i + 1)].reshape(48, 2, packet[k].shape[-1])
            for k in old.old.FIELDS
        }
        slot = cross.prior.reader(net, name, held, meta)(np.arange(48))
        features = torch.from_numpy(u["features"][s, r])
        base = old.balance(slot.raw)
        grad = torch.from_numpy(u["gradient"][s, r])
        v, timing = paired(slot, features, base, hist, grad, readers, other)
        for h in (0, 6):
            np.testing.assert_allclose(
                v[:, 0, h, ..., 0, 0, 0],
                u["margin"][:, h, s, r, :, 0, 0, 0],
                atol=1e-6,
                rtol=0,
            )
        if i in (28, 35):
            for k in range(2):
                x = cross.prior.encode(features, hist[k], base, True)
                checks.append(
                    cross.live(
                        net,
                        tok,
                        slot,
                        a["full"][i * 48 : (i + 1) * 48],
                        a["family"],
                        x,
                        readers[k][0],
                    )
                )
        times.append(timing)
        rows.append(v)
        print("transfer", i - 27, 8, perf_counter() - start, flush=True)
    if versions != [p._version for p in net.parameters()]:
        raise ValueError("Model changed")
    margins = np.stack(rows, axis=3).reshape(2, 2, 7, 4, 2, 48, 4, 2, 32)
    io.save(
        dest,
        {
            "run": n,
            "registration": REG,
            "revision": rev,
            "mapped": mapped,
            "name": name,
            "heads": cross.HEADS,
            "sources": [PINS[6645 + j], PINS[6672], *sources, PINS[6694]],
            "seconds": perf_counter() - start,
            "layout": "Fixed decision margins by training seed, trust rule, reader, new style, role, ticket, condition, population and path. R6672 exact features, bases and gradients. Same sampled observation positions for all rules and readers. No hidden grade or damage key used.",
        },
        {"margin": margins, "timing": np.stack(times), "live": np.array(checks)},
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(x) for x in sys.argv[2:]))
