"""R9077. Intervene before Qwen block 18 on exactly the same full sequence."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import qwen35_checkpoint as q
import rtm_repair_memodaytenantflip_data as data
import rtm_repair_memodaythin_layer as layer
import torch
from rtm_repair_memodaypacked_layer import general
from rtm_repair_memodayreroute_run import prefix, readout
from rtm_repair_memodaytenantflip_layer import Memory


def writer(mem, row, col, slots, tenant, kind):
    def change(inp):
        out = inp.clone()
        out[row, col] = mem(inp[row, col], slots, tenant, simple=(kind == 1))
        return out

    return change


@torch.no_grad()
def capture(net, tok, obs, ep):
    head = layer.Reader({k: obs[k] for k in ("mean", "scale", "coef")}, "cpu")
    mem = Memory(obs)
    block = net.model.language_model.layers[17]
    if layer.depth(net)[2] != 18 or block.block_type != "linear_attention":
        raise ValueError("Wrong Qwen block")
    start = perf_counter()
    scores = torch.empty(3, 2, 2, 64, 4)
    direction = torch.empty(3, 2, 64)
    base = torch.empty(64, 4)
    ms = np.zeros((3, 2, 2, 32))
    encode = np.zeros(32)
    writes = np.zeros((3, 32))
    obsbytes = sum(
        t.element_size() * t.numel() for t in (mem.first, mem.second, mem.relation)
    )
    states = []
    checks = []
    fb = []
    row = torch.arange(8)
    first = torch.from_numpy(ep["left"])
    second = torch.from_numpy(ep["right"])
    for b in range(32):
        tic = perf_counter()
        i = 2 * b
        sl = slice(i, i + 2)
        slots = torch.arange(i, i + 2).repeat_interleave(4)
        lang = slots % 2
        ids = [
            layer.prompt(tok, j, obs["questions"][j], r)
            for j in range(i, i + 2)
            for r in obs["reports"][j]
        ]
        col = torch.tensor([len(t) - 1 for t in ids])
        plain, h, kwargs = prefix(net, ids, block)
        base[sl] = readout(plain, head, lang).reshape(2, 4)
        encode[b] = 1000 * (perf_counter() - tic)
        x = h[row, col]
        states.append(x)
        fb.append(mem.read(x, lang))
        erased = block(h.clone(), **kwargs)[row, col]
        if not torch.equal(erased, plain):
            raise ValueError("Erase mismatch")
        for p in range(3):
            tic = perf_counter()
            mem.update(first, second[p])
            writes[p, b] = 1000 * (perf_counter() - tic)
            if b == 0:
                direction[p] = mem.relation
            if not torch.equal(direction[p], mem.relation):
                raise ValueError("Unstable memory")
            for tenant, kind in np.ndindex(2, 2):
                apply = writer(mem, row, col, slots, tenant, kind)
                tic = perf_counter()
                z = block(apply(h), **kwargs)[row, col]
                scores[p, tenant, kind, sl] = readout(z, head, lang).reshape(2, 4)
                ms[p, tenant, kind, b] = 1000 * (perf_counter() - tic)
                if b == 0 and p == 0:
                    whole, _, _ = prefix(net, ids, block, apply)
                    checks.append((whole - z).abs().max().item())
                    if not torch.equal(whole, z):
                        raise ValueError("Full sequence intervention mismatch")
        if b % 8 == 7:
            print("evaluated", b + 1, round(perf_counter() - start, 2), flush=True)
    # A general prompt deliberately has no tenant namespace.
    diagnostic = general(net, tok, lambda x, _: mem(x), "cpu")
    return {
        "states": torch.cat(states).reshape(64, 4, -1).numpy(),
        "fb": torch.cat(fb).reshape(64, 4, 2).numpy(),
        "direction": direction.numpy(),
        "scores": scores.numpy(),
        "base": base.numpy(),
        "latency": ms,
        "writeMs": writes,
        "encodeMs": encode,
        "checks": np.array(checks),
        "general": diagnostic,
        "memoryBytes": np.array(obsbytes),
    }


def main(path, root, dest):
    out = Path(dest) / data.file(9077, "qwen").name
    if out.exists() or out.with_suffix(".npz").exists():
        raise FileExistsError(out)
    obs, ep = [
        data.io.load(Path(root) / data.file(n, k).name, data.PINS[n])
        for n, k in ((9075, "data"), (9076, "extra"))
    ]
    torch.set_num_threads(4)
    start = perf_counter()
    net, tok = q.load_checkpoint(Path(path))
    versions = [p._version for p in net.parameters()]
    raw = capture(net, tok, obs, ep)
    if versions != [p._version for p in net.parameters()] or any(
        not np.isfinite(x).all() for x in raw.values()
    ):
        raise ValueError("Parameters changed or invalid measurement")
    data.io.save(
        out,
        {
            "run": 9077,
            "registration": data.REG,
            "sources": [data.PINS[n] for n in (9075, 9076)],
            "name": "qwen",
            "revision": q.REVISION,
            "torch": str(torch.__version__),
            "seconds": perf_counter() - start,
            "device": "cpu",
            "layout": "Actual Qwen scores by phase, tenant, learned/simple write, policy-language and report. Complementary worlds share identical sequence. Unbound general prompts. Sequential timings in ms exclude model load. CPU memory bytes are evidence and relations only.",
        },
        raw,
    )


if __name__ == "__main__":
    name, path, root, dest = sys.argv[1:]
    if name != "qwen":
        raise ValueError("Expected Qwen")
    main(path, root, dest)
