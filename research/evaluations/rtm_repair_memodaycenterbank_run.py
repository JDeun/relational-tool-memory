"""R9033. Local CPU capture with actual writes, erasure and re-execution after correction."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import qwen35_checkpoint as q
import rtm_repair_memodaycenterbank_data as data
import rtm_repair_memodaythin_layer as layer
import torch
from rtm_repair_memodaycenterbank_layer import Bank, advance
from rtm_repair_memodaypacked_layer import general


@torch.no_grad()
def capture(net, tok, obs, ep):
    head = layer.Reader({k: obs[k] for k in ("mean", "scale", "coef")}, "cpu")
    record = []
    start = perf_counter()
    for p in range(0, 64, 4):
        slot = torch.arange(p, p + 4).repeat_interleave(2)
        ids = [
            layer.prompt(tok, i, obs["questions"][i], r)
            for i in range(p, p + 4)
            for r in obs["refs"][i]
        ]
        record.append(advance(net, ids, slot, head))
    pairs = torch.cat([e["before"] for e in record]).reshape(64, 2, -1)
    refs = torch.cat([e["score"] for e in record]).reshape(64, 2)
    bank = Bank(pairs, refs, head)
    setup = perf_counter() - start
    print("Prepared", setup, flush=True)
    obscores = np.empty((3, 3, 64, 4), np.float32)
    ms = np.zeros((3, 3, 32))
    updates = np.empty(3)
    trace = {
        k: np.empty((3, 64, 4), dtype=d)
        for k, d in (
            ("sim", np.float32),
            ("gate", bool),
            ("late", np.float32),
            ("projected", np.float32),
        )
    }
    inputs = []
    tokens = []
    for phase, address in enumerate(ep["address"]):
        tic = perf_counter()
        bank.write(pairs, refs, torch.as_tensor(address))
        updates[phase] = 1000 * (perf_counter() - tic)
        for b, order in enumerate(ep["order"][phase]):
            p = 2 * b
            slot = torch.arange(p, p + 2).repeat_interleave(4)
            selected = slice(p, p + 2)
            rows = {}
            for kind in order:
                tic = perf_counter()
                ids = [
                    layer.prompt(tok, i, obs["questions"][i], r)
                    for i in range(p, p + 2)
                    for r in obs["reports"][i]
                ]
                v = advance(net, ids, slot, head, bank, int(kind))
                value = v["score"].numpy().reshape(2, 4)
                _ = value > 0
                ms[phase, kind, b] = 1000 * (perf_counter() - tic)
                obscores[phase, kind, selected] = value
                rows[kind] = v
            base = rows[0]
            for key in ("before", *trace):
                if not all(torch.equal(base[key], rows[k][key]) for k in (1, 2)):
                    raise ValueError("Unmatched pre-edit state or metadata")
            for key, arr in trace.items():
                arr[phase, selected] = base[key].numpy().reshape(2, 4)
            if phase == 0:
                inputs.append(base["before"])
                tokens.append(base["padded"].item())
            elif not torch.equal(inputs[b], base["before"]):
                raise ValueError("Previous write leaked into query")
            if b % 8 == 7:
                print(
                    "measured",
                    phase,
                    b + 1,
                    round(perf_counter() - start, 2),
                    flush=True,
                )
    diagnostics = general(net, tok, bank, "cpu")
    return (
        trace
        | ep
        | {
            "pairs": pairs.numpy(),
            "refs": refs.numpy(),
            "states": torch.cat(inputs).reshape(64, 4, -1).numpy(),
            "scores": obscores,
            "latency": ms,
            "writeMs": updates,
            "setupMs": np.array(1000 * setup),
            "padded": np.array(tokens),
            "general": diagnostics,
            "depth": np.array(layer.depth(net)),
        }
    )


def main(path, root, dest):
    base = Path(root)
    out = Path(dest) / data.file(9033, "qwen").name
    if out.exists() or out.with_suffix(".npz").exists():
        raise FileExistsError(out)
    obs, ep = [
        data.io.load(base / data.file(n, k).name, data.PINS[n])
        for n, k in ((9031, "data"), (9032, "extra"))
    ]
    torch.set_num_threads(4)
    start = perf_counter()
    net, tok = q.load_checkpoint(Path(path))
    versions = [p._version for p in net.parameters()]
    raw = capture(net, tok, obs, ep)
    if versions != [p._version for p in net.parameters()] or any(
        not np.isfinite(x).all() for x in raw.values()
    ):
        raise ValueError("Parameter change or bad measurement")
    data.io.save(
        out,
        {
            "run": 9033,
            "registration": data.REG,
            "sources": [data.PINS[n] for n in (9031, 9032)],
            "name": "qwen",
            "revision": q.REVISION,
            "torch": str(torch.__version__),
            "seconds": perf_counter() - start,
            "device": "cpu",
            "layout": "Normal, swapped, restored. Within each phase the real branches are erase, accepted full residual correction, unconditional correction. Last real tokens only. CPU milliseconds by batch excluding bookkeeping. General diagnostics after restored writes.",
        },
        raw,
    )


if __name__ == "__main__":
    name, path, root, dest = sys.argv[1:]
    if name != "qwen":
        raise ValueError("Expected qwen")
    main(path, root, dest)
