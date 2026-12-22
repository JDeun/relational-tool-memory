"""R8144–45. Compare selected and opposite record writes on identical prompts."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_repair_memointentpair_data as p
import torch
from rtm_repair_memopairwrite_run import (
    Memory,
    field,
    general,
    prompts,
    selector,
    similarities,
)


class Selected(Memory):
    """The first eight slots contain the same public bits as in the soft writer.
    In this path only, column eight supplies a discrete choice, not a similarity.
    """

    def relation(self, x):
        old = 4 + 2 * x[:, 8].long()
        row = torch.arange(len(x), device=x.device)
        return x[row, old] * x[row, old + 1]


def route(choices, sim, scale, weight):
    n = len(choices)
    idx = np.arange(n)
    if n % 4 or choices.shape != (n, 2) or sim.shape != (n, 2, 6):
        raise ValueError("Unpaired selection inputs")

    def paired(v):
        m = v - v[idx ^ 1]
        return (m - m[idx ^ 2]) / 2

    c = choices.astype(float)
    s = sim.astype(float)
    u = paired(c[:, 0] - c[:, 1])
    r = paired(((s[:, 0] - s[:, 1]) / scale) @ weight.astype(float))
    value = np.where(u == 0, r, u)
    chosen = (value < 0) | ((value == 0) & (idx % 2 == 1))
    return chosen.astype(np.int64), u, r


def restore(raw, width, name, device, kind):
    m = kind(width)
    state = {
        k[len(name) + 1 :]: torch.from_numpy(a)
        for k, a in raw.items()
        if k.startswith(name + "_")
    }
    m.load_state_dict(state, strict=True)
    return m.eval().requires_grad_(False).to(device)


@torch.no_grad()
def evaluate(net, mems, block, e, chosen):
    soft = e["features"]
    hard = soft.clone()
    hard[:, 8:] = 0
    hard[:, 8] = chosen
    original = hard.clone()
    n = len(chosen)
    logits = np.empty((n, len(p.ARMS), 8), np.float32)
    times = []
    for j, name in enumerate(p.ARMS):
        start = perf_counter()
        if name in ("corrupt", "restore"):
            # Change the most recent status of only the first displayed record.
            # Reuse that very tensor after intervention, including on restoration.
            hard[:, 5].neg_()
        z = hard
        if name == "soft":
            z = soft
        elif name == "opposite":
            z = hard.clone()
            z[:, 8] = 1 - chosen
        view = {**e, "features": z}
        mem = mems.get(name, mems["selected"])
        path = (
            name if name in ("external", "off", "noJoint", "noIndividuals") else "slot"
        )
        for i in range(0, n, 16):
            ix = torch.arange(i, min(i + 16, n), device=z.device)
            logits[i : i + 16, j] = (
                field(net, mem, block, view, ix, path, e["lane"][ix]).cpu().numpy()
            )
        times.append(perf_counter() - start)
        print("evaluated", name, flush=True)
    if not torch.equal(original, hard):
        raise AssertionError("Did not restore the same record")
    return logits, np.array(times)


@torch.no_grad()
def collect(net, tok, v, raw, device):
    start = perf_counter()
    n = len(v["train"])
    np.testing.assert_array_equal(v["keys"][:n], raw["keys"][:n])
    before = general(net, tok, v["general"], device)
    sim = similarities(net, tok, v, device)
    np.testing.assert_allclose(sim[:n], raw["sim"][:n], rtol=0, atol=1e-5)
    sim[:n] = raw["sim"][:n]
    width = net.lm_head.weight.shape[1]
    layers = net.model.language_model.layers
    if int(raw["layer"]) != len(layers) // 3:
        raise ValueError("Unexpected layer")
    block = layers[len(layers) // 3]
    mems = {
        k: restore(
            raw,
            width,
            "external" if k == "external" else "slot",
            device,
            Memory if k == "soft" else Selected,
        )
        for k in ("selected", "external", "soft")
    }
    data = prompts(tok, v, slice(n, None))
    scale = raw["scale"]
    d = (sim[n:, 0] - sim[n:, 1]) / scale
    keys = v["keys"][n:]
    features = np.column_stack(
        (keys.astype(np.float32) * 2 - 1, d, d[np.arange(len(d)) ^ 1])
    ).astype(np.float32)
    e = {
        k: torch.tensor(a, device=device)
        for k, a in dict(**data, features=features, lane=keys[:, 3]).items()
    }
    prep = perf_counter() - start
    start = perf_counter()
    choice, rows = selector(net, tok, v, n, device)
    selected, u, r = route(choice, sim[n:], scale, raw["slot_router"])
    choice_time = perf_counter() - start
    print("inputs", data["tokens"].shape, int(rows), flush=True)
    logits, times = evaluate(net, mems, block, e, torch.tensor(selected, device=device))
    np.testing.assert_array_equal(e["tokens"].cpu().numpy(), data["tokens"])
    np.testing.assert_array_equal(e["features"].cpu().numpy(), features)
    diff = np.abs(before - general(net, tok, v["general"], device)).max(-1)
    return dict(
        **data,
        features=features,
        keys=v["keys"],
        sim=sim,
        scale=scale,
        **{a: raw[a] for a in ("slot_router", "external_router", "single_router")},
        choices=choice,
        choiceRows=rows,
        selected=selected,
        choiceMargin=u,
        routerMargin=r,
        amountLogits=logits,
        prepSeconds=np.array(prep),
        choiceSeconds=np.array(choice_time),
        testSeconds=times,
        generalMax=diff,
        restoreError=np.array(abs(logits[:, 0] - logits[:, -1]).max()),
    )


def run(name, path, root, out, device="cuda"):
    import rtm_failure_log_read as checkpoint

    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    j = p.MODELS.index(name)
    n = 8144 + j
    dest = out / p.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    start = perf_counter()
    v = p.public(p.io.load(root / p.DEST.name, p.PINS[8143]))
    src = root / p.first.file(8123 + j, name).name
    raw = p.io.load(src, p.PINS[8123 + j])
    meta = json.loads(src.read_text())
    net, tok, rev, mapped = checkpoint.reader(name, path, out)
    if (
        net.training
        or any(t.requires_grad for t in net.parameters())
        or meta["name"] != name
        or meta["revision"] != rev
    ):
        raise ValueError("Unexpected backbone")
    net.to(device)
    versions = [t._version for t in net.parameters()]
    x = collect(net, tok, v, raw, device)
    if [t._version for t in net.parameters()] != versions or not all(
        np.isfinite(a).all() for a in x.values()
    ):
        raise ValueError("Invalid frozen capture")
    p.io.save(
        dest,
        {
            "run": n,
            "registration": p.REG,
            "sources": [p.PINS[8143], p.PINS[8123 + j]],
            "name": name,
            "revision": rev,
            "mapped": mapped,
            "arms": p.ARMS,
            "hardware": torch.cuda.get_device_name() if device == "cuda" else "CPU",
            "device": device,
            "torch": str(torch.__version__),
            "seconds": perf_counter() - start,
            "layout": "R8123–24 weights, fixed. Both display orders used in selecting the service. Each raw amount comes from a single display. Change only the first current bit in memory, keeping all text unchanged; use the same tensor on restore.",
        },
        x,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])
