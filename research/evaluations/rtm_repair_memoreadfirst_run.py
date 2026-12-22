"""R8306–07. Look up the episode only when the hidden-state gate allows it."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_repair_memoreadfirst_data as d
import torch
from rtm_repair_memofollow_run import format_case
from rtm_repair_memoreadfirst_layer import Frozen, Store, Values, delayed
from rtm_repair_memosplit_run import fingerprint


def tokens(tok, base, plan, probe_position):
    ix = plan["testIndex"]
    pos = 128 + ix
    row = np.where(np.isin(probe_position[ix], [0, 1]), 2, 1)
    part = "test"
    seq, limits = [], []

    def encode(text, start=False):
        return list(tok(text, add_special_tokens=start).input_ids)

    for i, j, text in zip(pos, row, plan[part + "Text"], strict=True):
        request = format_case(
            base["language"][i], base["conditions"][i], base["bits"][i, j]
        )
        left, right = text.split(". ")
        prefix = encode(request + "\n", True)
        first = encode(left + ".")
        second = encode(" " + right)
        limits.append(
            (
                len(prefix),
                len(prefix) + len(first),
                len(prefix) + len(first) + len(second),
            )
        )
        seq.append(prefix + first + second)
    suffix = encode('\n{"rush":')
    if len(suffix) < 5:
        suffix = encode("\nTool arguments") + suffix
    sep = encode("\n")
    if len(sep) != 1:
        raise ValueError("Unexpected newline")
    width = max(map(len, seq))
    return (
        np.array([s + sep * (width - len(s)) + suffix for s in seq]),
        np.array(limits),
        row,
    )


def as_np(x):
    return x.detach().cpu().numpy()


@torch.no_grad()
def collect(net, tok, base, plan, raw, prior, fitted, device):
    eq = np.testing.assert_array_equal
    block = net.model.language_model.layers[int(raw["layer"])]
    model = Values(net.lm_head.weight.shape[-1])
    model.load_state_dict(
        {k: torch.from_numpy(prior["slot_" + k]) for k in model.state_dict()}
    )
    model = model.eval().requires_grad_(False).to(device)
    eq(fingerprint(model), raw["fingerprints"][0])
    gate = Frozen(fitted).eval().to(device)
    # Schedule the public state before model invocation. The gate sees no
    # profile, lookup index, diagnostic label or partner example.
    pos = (raw["states"] == raw["partialchoice"][:, None]).argmax(1)
    seq, bounds, row = tokens(tok, base, plan, pos)
    ix = plan["testIndex"]
    public = torch.as_tensor(
        2 * base["bits"][128 + ix, row] - 1, device=device, dtype=torch.float32
    )
    store = Store(raw)
    ids = torch.as_tensor(raw["ids"], device=device)
    seq_t = torch.as_tensor(seq, device=device)
    bounds_t = torch.as_tensor(bounds, device=device)
    n = len(seq)
    d = {
        "tokens": seq,
        "bounds": bounds,
        "row": row,
        "base": np.empty((n, 2), np.float32),
        "first": np.empty(n, int),
        "logits": np.empty((n, 2, 5, 2), np.float32),
        "after": np.empty((n, 2), int),
        "kl": np.empty((n, 2), float),
        "scores": np.empty((n, 2), float),
        "cosine": np.empty(n, float),
        "mass": np.empty((n, 2, 8), float),
        "allow": np.empty((n, 2, 5), bool),
        "access": np.empty((n, 2, 5), int),
        "maxDiff": np.zeros((n, 2, 2), np.float32),
        "timing": np.zeros((2, 5)),
    }
    for start in range(0, n, 16):
        a = np.arange(start, min(n, start + 16))
        b = plan["mate"][a]
        ref = (
            net(input_ids=seq_t[a], use_cache=False, logits_to_keep=1)
            .logits[:, -1]
            .float()
        )
        d["base"][a] = as_np(ref.index_select(1, ids))
        d["first"][a] = as_np(ref.argmax(-1))
        for bit in range(2):
            for k, (indices, arm) in enumerate(
                ((a, "slot"), (b, "slot"), (a, "slot"), (a, "pool"), (a, "winner"))
            ):
                then = perf_counter()
                y, (scores, cos, allow, fetched, mass) = delayed(
                    net,
                    block,
                    model,
                    gate,
                    store,
                    seq_t[indices],
                    bounds_t[indices],
                    ix[indices],
                    public[indices],
                    bit,
                    arm,
                )
                d["logits"][a, bit, k] = as_np(y.index_select(1, ids))
                d["timing"][bit, k] += perf_counter() - then
                d["access"][a, bit, k] = as_np(fetched)
                d["allow"][a, bit, k] = as_np(allow)
                eq(as_np(fetched), np.where(as_np(allow), ix[indices], -1))
                if k == 1:
                    continue
                diff = (y - ref).abs().amax(-1).masked_fill(allow, 0)
                d["maxDiff"][a, bit, 0] = np.maximum(
                    d["maxDiff"][a, bit, 0], as_np(diff)
                )
                if k == 0:
                    first = y
                    if bit == 0:
                        d["scores"][a] = as_np(scores)
                        d["cosine"][a] = as_np(cos)
                    d["mass"][a, bit] = as_np(mass)
                    d["after"][a, bit] = as_np(y.argmax(1))
                    lp = ref.double().log_softmax(-1)
                    kl = (lp.exp() * (lp - y.double().log_softmax(-1))).sum(-1)
                    if kl.min() < -1e-10:
                        raise ValueError("Negative KL")
                    d["kl"][a, bit] = as_np(kl.clamp_min(0))
                if k == 2:
                    d["maxDiff"][a, bit, 1] = as_np((first - y).abs().amax(-1))
                eq(as_np(scores), d["scores"][a])
                eq(as_np(cos), d["cosine"][a])
                eq(as_np(mass), d["mass"][a, bit])
        if (start + 16) % 128 == 0:
            print("sequences", start + 16, flush=True)
    eq(fingerprint(model), raw["fingerprints"][0])
    eq(d["maxDiff"], 0)
    eq(d["access"][:, 0], d["access"][:, 1])
    eq(d["access"][:, :, 1], d["access"][plan["mate"], :, 0])
    eq(d["logits"][:, :, 0], d["logits"][:, :, 2])
    d["requestsRead"] = np.asarray(sum(map(len, store.reads)))
    eq(d["requestsRead"], d["allow"].sum())
    return d


def run(name, path, root, out, device="cuda"):
    import rtm_failure_log_read as checkpoint

    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    j = d.MODELS.index(name)
    n = 8306 + j
    dest = out / d.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    start = perf_counter()
    files = (
        d.p.last.previous.file(8240 + j, name),
        d.p.DEST,
        d.p.file(8273 + j, name),
        d.old.file(8294 + j, name),
        d.DEST,
    )
    pins = [d.PINS[i] for i in (8240 + j, 8272, 8273 + j, 8294 + j, 8305)]
    prior, base, raw, fitted, plan = [
        d.io.load(root / f.name, pin) for f, pin in zip(files, pins, strict=True)
    ]
    net, tok, rev, mapped = checkpoint.reader(name, path, out)
    if (
        net.training
        or any(t.requires_grad for t in net.parameters())
        or rev != json.loads((root / files[2].name).read_text())["revision"]
    ):
        raise ValueError("Frozen backbone required")
    net.to(device)
    ver = [t._version for t in net.parameters()]
    data = collect(net, tok, base, plan, raw, prior, fitted, device)
    if ver != [t._version for t in net.parameters()] or not all(
        np.isfinite(x).all() for x in data.values()
    ):
        raise ValueError("Invalid capture")
    d.io.save(
        dest,
        {
            "run": n,
            "registration": d.REG,
            "sources": pins,
            "name": name,
            "revision": rev,
            "mapped": mapped,
            "hardware": torch.cuda.get_device_name() if device == "cuda" else "CPU",
            "device": device,
            "torch": str(torch.__version__),
            "seconds": perf_counter() - start,
            "layout": "Same fitted module. Per batch A-B-A then mass and max. Both reply branches, lookup IDs and exact recovery in vocabulary logits.",
        },
        data,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])
