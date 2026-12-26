"""R9057. Full Qwen causal prefix plus real residual writes through the readout block."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import qwen35_checkpoint as q
import rtm_repair_memodayreroute_data as data
import rtm_repair_memodaythin_layer as layer
import torch
from rtm_repair_memodaycenterbank_layer import advance
from rtm_repair_memodaypacked_layer import general
from rtm_repair_memodayreroute_layer import Bank


def readout(z, head, lang):
    return (((z - head.mean[lang]) / head.scale[lang]) * head.coef[lang]).sum(-1)


def prefix(net, ids, block, edit=None):
    trace = []

    def hook(module, args, kwargs):
        if not args or trace:
            raise ValueError("Expected exactly one positional sequence")
        h = args[0]
        if edit is not None:
            h = edit(h)
        trace.append((h.clone(), dict(kwargs, past_key_values=None, use_cache=False)))
        return (h, *args[1:]), kwargs

    with block.register_forward_pre_hook(hook, with_kwargs=True):
        plain, _, _ = layer.early(net, ids, "cpu")
    return plain, *trace[0]


def memory(net, tok, obs, head):
    record = []
    for p in range(0, 64, 4):
        slot = torch.arange(p, p + 4).repeat_interleave(2)
        ids = [
            layer.prompt(tok, i, obs["memory"][i], r)
            for i in range(p, p + 4)
            for r in obs["refs"][i]
        ]
        record.append(advance(net, ids, slot, head))
    return (
        torch.cat([r["before"] for r in record]).reshape(64, 2, -1),
        torch.cat([r["score"] for r in record]).reshape(64, 2),
    )


@torch.no_grad()
def capture(net, tok, obs, ep):
    head = layer.Reader({k: obs[k] for k in ("mean", "scale", "coef")}, "cpu")
    block = net.model.language_model.layers[17]
    if block.block_type != "linear_attention" or layer.depth(net)[2] != 18:
        raise ValueError("Expected Qwen 18th linear attention block")
    start = perf_counter()
    pairs, refs = memory(net, tok, obs, head)
    bank = Bank(pairs, refs, torch.from_numpy(obs["origin"]))
    setup = perf_counter() - start
    print("Prepared", setup, flush=True)
    assigned = torch.from_numpy(ep["address"])
    pools = torch.from_numpy(ep["pools"])
    chosen = torch.empty(3, 4, 64, 4, dtype=torch.long)
    initial = torch.empty(3, 64, 4, dtype=torch.long)
    scores = torch.empty(3, 7, 64, 4)
    direct = torch.empty(64, 4)
    ms = np.zeros((3, 7, 32))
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
        ids = [
            layer.prompt(tok, j, obs["questions"][j], r)
            for j in range(i, i + 2)
            for r in obs["reports"][j]
        ]
        col = torch.tensor([len(t) - 1 for t in ids])
        plain, h, kwargs = prefix(net, ids, block)
        x = h[row, col]
        direct[sl] = readout(plain, head, lang).view(2, 4)
        states.append(x)
        encode[b] = 1000 * (perf_counter() - start_batch)

        def edit(w, col=col):
            def apply(hidden):
                out = hidden.clone()
                out[row, col] = bank.edit(hidden[row, col], w)
                return out

            return apply

        for p in range(3):
            index = assigned[p, slots]
            routes = []
            for j, k in enumerate(data.WIDTHS):
                a, w = bank.route(x, index, pools[j, slots, :k])
                if j:
                    torch.testing.assert_close(a, initial[p, sl].flatten())
                else:
                    initial[p, sl] = a.view(2, 4)
                chosen[p, j, sl] = w.view(2, 4)
                routes.append(w)
            for t, w in enumerate([torch.full_like(index, -1), index, a, *routes]):
                tic = perf_counter()
                z = block(edit(w)(h), **kwargs)[row, col]
                y = readout(z, head, lang)
                ms[p, t, b] = 1000 * (perf_counter() - tic)
                scores[p, t, sl] = y.view(2, 4)
                if t == 0 and not torch.equal(z, plain):
                    raise ValueError("Erasing memory failed to match full path")
                if b == 0 and p == 1 and t in (1, 6):
                    whole, _, _ = prefix(net, ids, block, edit(w))
                    checks.append(
                        [(w >= 0).sum().item(), (whole - z).abs().max().item()]
                    )
                    if not torch.equal(whole, z):
                        raise ValueError("Write failed to match full path")
        if b % 4 == 3:
            print("measured", b + 1, round(perf_counter() - start, 2), flush=True)
    diagnostics = general(net, tok, bank, "cpu")
    return {
        "states": torch.cat(states).reshape(64, 4, -1).numpy(),
        "pairs": pairs.numpy(),
        "refs": refs.numpy(),
        "initial": initial.numpy(),
        "chosen": chosen.numpy(),
        "scores": scores.numpy(),
        "direct": direct.numpy(),
        "latency": ms,
        "setupMs": np.array(setup * 1000),
        "encodeMs": encode,
        "checks": np.array(checks),
        "general": diagnostics,
    }


def main(path, root, dest):
    out = Path(dest) / data.file(9057, "qwen").name
    if out.exists() or out.with_suffix(".npz").exists():
        raise FileExistsError(out)
    obs, ep = [
        data.io.load(Path(root) / data.file(n, k).name, data.PINS[n])
        for n, k in ((9055, "data"), (9056, "extra"))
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
            "run": 9057,
            "registration": data.REG,
            "sources": [data.PINS[n] for n in (9055, 9056)],
            "name": "qwen",
            "revision": q.REVISION,
            "torch": str(torch.__version__),
            "seconds": perf_counter() - start,
            "device": "cpu",
            "layout": "Scores by phase, erased, unconditional, gated, rerouted by four widths. Full common sequence saved in RAM before block 18 for replay. Encoding includes normal block and reader. Branch milliseconds cover edited block and reader, excluding selection. First batch checks unconditional and full-width during swap.",
        },
        raw,
    )


if __name__ == "__main__":
    name, path, root, dest = sys.argv[1:]
    if name != "qwen":
        raise ValueError("Expected Qwen")
    main(path, root, dest)
