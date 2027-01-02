"""R7460–61. Restore matrices without old model outputs and write inside one live forward."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_failure_log_read as checkpoint
import rtm_repair_memolive_data as src
import torch
from rtm_repair_apimemo_run import part, prompts
from rtm_repair_memolearn_run import pad
from rtm_repair_memolive_layer import Episode, Live
from rtm_repair_tagbank_run import batches


def episode(calls, world, reverse):
    if world not in (0, 1) or reverse not in (0, 1):
        raise ValueError("Invalid display")
    (x, a, b), (y, c, d), (z, u, v) = calls
    return Episode(
        (x, (a, b)[world]), (y, (c, d)[world]), (z, (u, v)[reverse], (v, u)[reverse])
    )


def stages(calls, world, reverse):
    good = episode(calls, world, reverse)
    wrong = good.revise((calls[0, 0], calls[0, 2 - world]))
    missing = wrong.revise(None)
    return good, wrong, missing, missing.revise(good.past)


def tokens(tok, d):
    blank = part(tok, " ") * 17 + part(tok, "?")
    if len(blank) != 18:
        raise ValueError("Unexpected fixed slot")
    values = np.broadcast_to(np.array(blank), (32, 2, 1, 18))
    return prompts(tok, d["runs"], d["rows"], values)[0]


def ordinary(net, tok, live, d, device):
    errors, first, last, norm = [], [], [], []
    for text, (item, world, display) in zip(d["general"], d["assigned"], strict=True):
        x = torch.tensor([part(tok, text, True)] * 2, device=device)
        before, empty = live.run(net, x, [None, None])
        after, move = live.run(net, x, [None, episode(d["runs"][item], world, display)])
        if empty.any():
            raise ValueError("Memory leaked into blocked control")
        errors.append((after - before).abs().amax(1))
        first.append(before.argmax(1))
        last.append(after.argmax(1))
        norm.append(move)
    return dict(
        zip(
            ["ordinaryError", "ordinaryFirst", "ordinaryLast", "ordinaryNorm"],
            [torch.stack(rows).cpu().numpy() for rows in (errors, first, last, norm)],
            strict=True,
        )
    )


def capture(net, tok, live, d, device, ids):
    texts = tokens(tok, d)
    neutral, lengths = pad(texts)
    logits = np.empty((4, 2, 128, 2), np.float32)
    norm = np.empty((4, 2, 128), np.float32)
    forwards = np.zeros(4, dtype=int)
    count = 0

    def counter(module, args):
        nonlocal count
        count += 1

    with net.register_forward_pre_hook(counter):
        for world in (0, 1):
            plan = [stages(d["runs"][i], world, reverse) for i, _, reverse in d["rows"]]
            for k in range(4):
                begin = count
                for ix, x in batches(texts):
                    y, move = live.run(net, x.to(device), [plan[i][k] for i in ix])
                    logits[k, world, ix] = y[:, ids].cpu().numpy()
                    norm[k, world, ix] = move.cpu().numpy()
                forwards[k] += count - begin
                print("world", world, "stage", k, flush=True)
    return {
        "neutral": neutral,
        "tokens": lengths,
        "logits": logits,
        "norm": norm,
        "forwards": forwards,
    }


@torch.no_grad()
def run(name, path, root, out, device="cuda"):
    start = perf_counter()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    j = src.MODELS.index(name)
    n = 7460 + j
    dest = out / src.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    d = src.io.load(root / src.DEST.name, src.PINS[7459])
    prior = root / f"rtm-autoresearch-{6899 + j}-prefix-repair-dispatch-{name}.json"
    src.io.load(prior, src.PINS[6899 + j])
    info = json.loads(prior.read_text())
    net, tok, rev, mapped = checkpoint.reader(name, path, out)
    ids, prefix = checkpoint.alternatives(tok)
    if (
        net.training
        or any(t.requires_grad for t in net.parameters())
        or rev != info["revision"]
        or ids != info["ids"]
    ):
        raise ValueError("Unexpected model")
    net.to(device)
    live = Live({k: d[name + "_" + k] for k in src.WEIGHTS}, device)
    params = list(net.parameters()) + list(live.parameters())
    versions = [t._version for t in params]
    raw = capture(net, tok, live, d, device, ids)
    raw.update(ordinary(net, tok, live, d, device))
    if versions != [t._version for t in params] or not all(
        np.isfinite(x).all() for x in raw.values()
    ):
        raise ValueError("Changed parameters or nonfinite trace")
    src.io.save(
        dest,
        {
            "run": n,
            "registration": src.REG,
            "sources": [src.PINS[k] for k in (7459, 6899 + j)],
            "name": name,
            "device": device,
            "hardware": torch.cuda.get_device_name() if device == "cuda" else "CPU",
            "revision": rev,
            "ids": ids,
            "prefix": prefix,
            "mapped": mapped,
            "torch": str(torch.__version__),
            "seconds": perf_counter() - start,
            "forwardRows": {"paired": 4 * 2 * 128, "ordinary": 24 * 4},
            "forwardTokens": {
                "paired": 8 * int(raw["tokens"].sum()),
                "ordinary": 4 * sum(len(part(tok, t, True)) for t in d["general"]),
            },
            "layout": "One pass per display per world per stage. Clean, conflicting, past removed, past restored. Two repeated ordinary rows under full mask and only-second-active.",
        },
        raw,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])
