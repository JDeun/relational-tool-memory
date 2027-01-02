"""R8315–16. Train crossed and fixed pairs, then write conditional evidence."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_repair_memotimecross_data as d
import torch
from rtm_repair_memobindroles_layer import Binding, pool
from rtm_repair_memodiscount_layer import Discount
from rtm_repair_memofollow_run import format_case
from rtm_repair_memoplaceone_layer import _hidden
from rtm_repair_memosplit_run import fingerprint
from rtm_repair_memotimecross_layer import SCHEDULE, History, apply


def tokens(tok, base, plan, probe_position, part):
    held = part == "test"
    ix = plan["testIndex" if held else "trainIndex"]
    pos = 128 * int(held) + ix
    row = np.where(probe_position[ix] <= 2, 3, 2) if held else np.full(len(ix), 2)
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
def collect(net, tok, base, plan, raw, prior, device):
    eq = np.testing.assert_array_equal
    block = net.model.language_model.layers[int(raw["layer"])]
    model = Discount(net.lm_head.weight.shape[-1])
    model.load_state_dict(
        {k: torch.from_numpy(prior["slot_" + k]) for k in model.state_dict()}
    )
    model = model.eval().requires_grad_(False).to(device)
    eq(fingerprint(model), raw["fingerprints"][0])
    pos = (raw["states"] == raw["partialchoice"][:, None]).argmax(1)
    d = {}

    def capture(part):
        seq, bounds, row = tokens(tok, base, plan, pos, part)
        d[part + "Tokens"], d[part + "Bounds"], d[part + "Row"] = seq, bounds, row
        chunks = list(
            zip(
                torch.as_tensor(seq, device=device).split(16),
                torch.as_tensor(bounds, device=device).split(16),
                strict=True,
            )
        )
        reads = []
        for batch, bound in chunks:

            def observe(_, args, kwargs, bound=bound):
                reads.append(pool(_hidden(args, kwargs), bound))

            with block.register_forward_pre_hook(observe, with_kwargs=True):
                net(input_ids=batch, use_cache=False, logits_to_keep=1)
        features = {k: torch.cat([r[k] for r in reads]) for k in ("Mean", "Query")}
        for k, v in features.items():
            d[part + k] = as_np(v)
        print("read", part, seq.shape, flush=True)
        return features, chunks

    labels = torch.as_tensor(plan["labels"], device=device)
    train, _ = capture("train")
    gate = Binding(train, labels)
    matched, _ = capture("matched")
    control = Binding(matched, labels)
    d["matchedDirections"] = as_np(control.directions)
    for k, v in gate.named_buffers():
        d[k] = as_np(v)

    test, chunks = capture("test")
    role, cos, allow = gate(test)
    d.update(roles=as_np(role), cosine=as_np(cos), allow=as_np(allow))
    ix = plan["testIndex"]
    public = torch.as_tensor(
        2 * base["bits"][128 + ix, d["testRow"]] - 1, dtype=torch.float32, device=device
    )
    store = History(raw)
    ids = torch.as_tensor(raw["ids"], device=device)
    n = len(ix)
    shape = (n, len(SCHEDULE))
    d.update(
        base=np.empty((n, 2), np.float32),
        first=np.empty(n, int),
        logits=np.empty((*shape, 2), np.float32),
        access=np.empty(shape, int),
        omit=np.empty(shape, bool),
        scores=np.empty((*shape, 8), np.float32),
        after=np.empty(shape, int),
        kl=np.empty(shape, float),
        maxDiff=np.zeros((n, 2), np.float32),
        timing=np.zeros(len(SCHEDULE)),
    )
    for i, (batch, bounds) in enumerate(chunks):
        a = slice(i * 16, (i + 1) * 16)
        ref = (
            net(input_ids=batch, use_cache=False, logits_to_keep=1)
            .logits[:, -1]
            .float()
        )
        d["base"][a] = as_np(ref.index_select(1, ids))
        d["first"][a] = as_np(ref.argmax(-1))
        lp = ref.double().log_softmax(-1)
        for k, (bit, arm) in enumerate(SCHEDULE):
            start = perf_counter()
            y, trace = apply(
                net,
                block,
                model,
                gate,
                store,
                batch,
                bounds,
                ix[a],
                public[a],
                bit,
                arm,
            )
            score, cosine, enabled, fetched, omit, scores = trace
            d["logits"][a, k] = as_np(y.index_select(1, ids))
            d["timing"][k] += perf_counter() - start
            eq(as_np(enabled), d["allow"][a])
            np.testing.assert_allclose(as_np(score), d["roles"][a], rtol=0, atol=1e-10)
            np.testing.assert_allclose(
                as_np(cosine), d["cosine"][a], rtol=0, atol=1e-10
            )
            eq(as_np(fetched), np.where(d["allow"][a], ix[a], -1))
            d["access"][a, k] = as_np(fetched)
            d["omit"][a, k] = as_np(omit)
            d["scores"][a, k] = as_np(scores)
            d["after"][a, k] = as_np(y.argmax(-1))
            diff = (y - ref).abs().amax(-1).masked_fill(enabled, 0)
            d["maxDiff"][a, 0] = np.maximum(d["maxDiff"][a, 0], as_np(diff))
            kl = (lp.exp() * (lp - y.double().log_softmax(-1))).sum(-1)
            if kl.min() < -1e-10:
                raise ValueError("Negative KL")
            d["kl"][a, k] = as_np(kl.clamp_min(0))
            if k == 0:
                first = y
            if k == 2:
                d["maxDiff"][a, 1] = as_np((y - first).abs().amax(-1))
        if (i + 1) % 8 == 0:
            print("sequences", (i + 1) * 16, flush=True)
    eq(fingerprint(model), raw["fingerprints"][0])
    eq(d["maxDiff"], 0)
    d["requestsRead"] = np.asarray(sum(map(len, store.reads)))
    eq(d["requestsRead"], len(SCHEDULE) * d["allow"].sum())
    return d


def run(name, path, root, out, device="cuda"):
    import rtm_failure_log_read as checkpoint

    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    j = d.MODELS.index(name)
    n = 8315 + j
    dest = out / d.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    start = perf_counter()
    files = (
        d.p.last.previous.file(8240 + j, name),
        d.p.DEST,
        d.p.file(8273 + j, name),
        d.DEST,
    )
    pins = [d.PINS[i] for i in (8240 + j, 8272, 8273 + j, 8314)]
    prior, base, raw, plan = [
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
    data = collect(net, tok, base, plan, raw, prior, device)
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
            "schedule": SCHEDULE,
            "layout": "Frozen model. Two role fits. Selective omission, query removal and original weighting with both replies. Full-vocabulary recovery.",
        },
        data,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])
