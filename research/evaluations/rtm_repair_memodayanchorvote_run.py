"""R9066. Controlled removal and automatic abstention through the real Qwen block."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import qwen35_checkpoint as q
import rtm_repair_memodayanchorvote_data as data
import rtm_repair_memodaythin_layer as layer
import torch
from rtm_repair_memodayanchorvote_layer import Lookup, grams
from rtm_repair_memodaypacked_layer import general
from rtm_repair_memodayreroute_run import memory, prefix, readout
from rtm_repair_replica_general import GENERAL


def probes(net, tok, bank):
    prompts = iter(GENERAL)
    selected = []

    def apply(x, i):
        question, _, _ = next(prompts)
        choice = bank.pick(
            x[None],
            torch.tensor([i]),
            (2 * torch.arange(32) + i % 2)[None],
            [grams(question)],
        )[0]
        selected.append(choice.item())
        return bank.edit(x[None], choice)[0]

    return general(net, tok, apply, "cpu"), np.asarray(selected)


def writer(row, col, bank, chosen):
    def edit(inp):
        out = inp.clone()
        out[row, col] = bank.edit(inp[row, col], chosen)
        return out

    return edit


@torch.no_grad()
def capture(net, tok, obs, ep):
    head = layer.Reader({k: obs[k] for k in ("mean", "scale", "coef")}, "cpu")
    block = net.model.language_model.layers[17]
    start = perf_counter()
    pairs, refs = memory(net, tok, obs, head)
    bank = Lookup(obs, pairs, refs)
    setup = perf_counter() - start
    print("Prepared", setup, flush=True)
    addresses = torch.from_numpy(ep["address"])
    pools = torch.from_numpy(ep["pools"])
    chosen = torch.empty(4, 3, 64, 4, dtype=torch.long)
    scores = torch.empty(4, 3, 64, 4)
    ms = np.zeros((4, 4, 32))
    encode = np.zeros(32)
    states = []
    checks = []
    row = torch.arange(8)
    for b in range(32):
        start_batch = perf_counter()
        i = 2 * b
        sl = slice(i, i + 2)
        slots = torch.arange(i, i + 2).repeat_interleave(4)
        lang = slots % 2
        texts = [
            (j, obs["questions"][j], r)
            for j in range(i, i + 2)
            for r in obs["reports"][j]
        ]
        ids = [layer.prompt(tok, *item) for item in texts]
        queries = [grams(question, r) for _, question, r in texts]
        col = torch.tensor([len(t) - 1 for t in ids])
        plain, h, kwargs = prefix(net, ids, block)
        x = h[row, col]
        states.append(x)
        encode[b] = 1000 * (perf_counter() - start_batch)
        for p in range(4):
            tic = perf_counter()
            route = bank.pick(x, addresses[p, slots], pools[p, slots], queries)
            ms[p, 0, b] = 1000 * (perf_counter() - tic)
            chosen[p, :, sl] = route.view(3, 2, 4)
            for t, w in enumerate([torch.full_like(slots, -1), *route[:2]]):
                tic = perf_counter()
                apply = writer(row, col, bank, w)
                z = block(apply(h), **kwargs)[row, col]
                scores[p, t, sl] = readout(z, head, lang).view(2, 4)
                ms[p, t + 1, b] = 1000 * (perf_counter() - tic)
                if t == 0 and not torch.equal(z, plain):
                    raise ValueError("Erase mismatch")
                if b == 0 and p == 1 and t:
                    whole, _, _ = prefix(net, ids, block, apply)
                    checks.append(
                        [(w >= 0).sum().item(), (whole - z).abs().max().item()]
                    )
                    if not torch.equal(whole, z):
                        raise ValueError("Write mismatch")
        if b % 8 == 7:
            print("measured", b + 1, round(perf_counter() - start, 2), flush=True)
    diagnostic, used = probes(net, tok, bank)
    return {
        "states": torch.cat(states).reshape(64, 4, -1).numpy(),
        "pairs": pairs.numpy(),
        "refs": refs.numpy(),
        "chosen": chosen.numpy(),
        "scores": scores.numpy(),
        "latency": ms,
        "setupMs": np.array(setup * 1000),
        "encodeMs": encode,
        "checks": np.array(checks),
        "general": diagnostic,
        "used": used,
    }


def main(path, root, dest):
    out = Path(dest) / data.file(9066, "qwen").name
    if out.exists() or out.with_suffix(".npz").exists():
        raise FileExistsError(out)
    obs, ep = [
        data.io.load(Path(root) / data.file(n, k).name, data.PINS[n])
        for n, k in ((9064, "data"), (9065, "extra"))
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
            "run": 9066,
            "registration": data.REG,
            "sources": [data.PINS[n] for n in (9064, 9065)],
            "name": "qwen",
            "revision": q.REVISION,
            "torch": str(torch.__version__),
            "seconds": perf_counter() - start,
            "device": "cpu",
            "layout": "Choices by phase, new, previous, lexical. Actual scores erased, new, previous. Milliseconds for combined lookup then three actual branches. General questions do not contain report markup.",
        },
        raw,
    )


if __name__ == "__main__":
    name, path, root, dest = sys.argv[1:]
    if name != "qwen":
        raise ValueError("Expected Qwen")
    main(path, root, dest)
