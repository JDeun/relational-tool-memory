"""R8690/1. Measure raw input through CPU date return with a resident backbone."""

import sys
from pathlib import Path

import numpy as np
import rtm_failure_log_read as checkpoint
import rtm_repair_memodayfresh_data as data
import rtm_repair_memodaystatus_layer as layer
import rtm_repair_memomatrix_live as live
import torch
from rtm_repair_memodaycontext_run import make_tail
from rtm_repair_memodayfresh_front import Front
from rtm_repair_memodayfresh_text import fit, predict
from rtm_repair_memodaypair_run import REVISIONS, clock
from rtm_repair_memodayprofile_clock import measure
from rtm_repair_memodaystatus_data import cue
from rtm_repair_memodaysubject_swap import _exchange
from torch.nn.functional import normalize


def encode(tail, tok, texts, device):
    lines = [list(tok(cue(x), add_special_tokens=True).input_ids) for x in texts]
    rec = {}
    for rows, tokens in live._batches(lines, device):
        for name, values in tail.collect(tokens).items():
            if name not in rec:
                rec[name] = values.new_empty((len(lines), values.shape[1]))
            rec[name].index_copy_(0, rows, values)
    return rec


@torch.no_grad()
def capture(tail, tok, public, episodes, name, device):
    def tensor(key):
        return torch.as_tensor(episodes[name + "_" + key], device=device)

    weight = tensor("weight")
    center = tensor("center")
    w = tensor("w")
    writer = tensor("writer")
    text = fit(public["train"], public["trainSwap"], episodes["y"])
    calls = np.zeros(4, dtype=np.int64)
    ids = np.arange(256)
    plan = public["plan"]
    order = public["order"]

    with Front(public, episodes) as front:

        def entry(k):
            def run(i):
                chunk = slice(i * 8, i * 8 + 8)
                before = front.calls
                lines, signed, dates = front.fetch(ids[chunk], order[chunk])
                calls[k] += front.calls - before
                swapped = [] if k == 1 else [_exchange(s) for s in lines]
                if k == 3:
                    role = predict(text, lines, swapped)
                    z = np.where(role >= 0, signed[:, 0], signed[:, 1])
                    return np.where(z >= 0, dates[:, 0], dates[:, 1])

                a = encode(tail, tok, lines + swapped, device)
                flags = a["h"].new_tensor(signed)
                pair = torch.as_tensor(dates, device=device)
                if k == 2:
                    x = torch.stack((a["h"], a["final"])).double() - center
                    feat = torch.cat(normalize(x, dim=-1).unbind(0), dim=-1)
                    role = normalize(feat[:8] - feat[8:], dim=-1) @ weight
                    z = torch.where(role >= 0, flags[:, 0], flags[:, 1])
                    return layer.scope.lookup(z, pair).cpu().numpy()

                primary = layer.pick(a, slice(0, 8))
                z = layer.intervene(tail, primary, w, flags)[0]
                if k == 0:
                    alt = layer.pick(a, slice(8, 16))
                    z = (z + layer.intervene(tail, alt, w, flags.flip(-1))[0]) / 2
                day = layer.scope.lookup(z, pair)
                logits = layer.scope.write(tail, primary, writer, day, "internal")[0]
                return logits.argmax(1).cpu().numpy()

            return run

        time, pred = measure([entry(k) for k in range(4)], plan, device)
        if calls.sum() != front.calls or not (calls == 3 * 8 * (32 + 4)).all():
            raise AssertionError("Unequal database access")
    return {
        "time": time,
        "timedPred": pred,
        "calls": calls,
        "order": order,
        "plan": plan,
    }


def run(name, path, root, out, device="cuda"):
    start = clock(device)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    j = data.MODELS.index(name)
    n = 8690 + j
    dest = out / data.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    public, episodes = [
        data.io.load(root / data.file(i, label).name, data.PINS[i])
        for i, label in ((8688, "data"), (8689, "extra"))
    ]
    net, tok, rev, mapped = checkpoint.reader(name, path, out)
    if (
        net.training
        or any(t.requires_grad for t in net.parameters())
        or rev != REVISIONS[j]
    ):
        raise ValueError("Unexpected checkpoint")
    net.to(device)
    tail = make_tail(net, tok)
    versions = [t._version for t in net.parameters()]
    raw = capture(tail, tok, public, episodes, name, device)
    if versions != [t._version for t in net.parameters()] or not all(
        np.isfinite(x).all() for x in raw.values()
    ):
        raise ValueError("Changed parameters or nonfinite trace")
    data.io.save(
        dest,
        {
            "run": n,
            "registration": data.REG,
            "sources": [data.PINS[8688], data.PINS[8689]],
            "name": name,
            "revision": rev,
            "mapped": mapped,
            "device": device,
            "hardware": torch.cuda.get_device_name() if device == "cuda" else "CPU",
            "torch": str(torch.__version__),
            "seconds": clock(device) - start,
            "ids": tail.ids.tolist(),
            "seed": 851811,
            "arms": data.ARMS,
            "schedule": 865704,
            "warmups": 4,
            "columns": data.COLUMNS,
            "layout": "Wall and process ms, incremental and peak CUDA bytes per 8 requests. Calls include four warmup batches. SQLite, signs, notice swaps and encoding included. No cross-request feature reuse.",
        },
        raw,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])
