"""R8294–95. Measure clause binding and actual internal writes on the same inputs."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_repair_memobindroles_data as d
import torch
from rtm_repair_memobindroles_layer import Binding, gated_forward, pool
from rtm_repair_memodiscount_layer import Discount
from rtm_repair_memofollow_run import format_case
from rtm_repair_memopair_support import table
from rtm_repair_memoplaceone_layer import _hidden
from rtm_repair_memoplaceone_run import forward
from rtm_repair_memosplit_run import fingerprint


def tokens(tok, base, plan, raw, part):
    test = part == "test"
    ix = plan[part + "Index"]
    pos = ix + 128 * int(test)
    # First displayed row other than the sole diagnostic. Training uses its old probe.
    if test:
        state = raw["states"]
        choice = raw["partialchoice"]
    else:
        a, b, c, e, q = base["bits"][:128].transpose(2, 0, 1)
        state = 4 * q + 2 * (a ^ b) + (c ^ e)
        choice = raw["choice"][:128]
    row = (state != choice[:, None]).argmax(1)[ix]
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
    m = Discount(net.lm_head.weight.shape[-1])
    m.load_state_dict({k: torch.from_numpy(prior["slot_" + k]) for k in m.state_dict()})
    m = m.eval().requires_grad_(False).to(device)
    eq(fingerprint(m), raw["fingerprints"][0])
    data = {}
    ids = torch.as_tensor(raw["ids"], device=device)

    def capture(part):
        seq, bounds, row = tokens(tok, base, plan, raw, part)
        data[part + "Tokens"] = seq
        data[part + "Bounds"] = bounds
        data[part + "Row"] = row
        chunks = list(
            zip(
                torch.as_tensor(seq, device=device).split(16),
                torch.as_tensor(bounds, device=device).split(16),
                strict=True,
            )
        )
        reads, plain = [], []
        for batch, bound in chunks:

            def observe(_, args, kwargs, bound=bound):
                reads.append(pool(_hidden(args, kwargs), bound))

            with block.register_forward_pre_hook(observe, with_kwargs=True):
                y = net(input_ids=batch, use_cache=False, logits_to_keep=1).logits[
                    :, -1
                ]
                if part == "test":
                    plain.append(y.float())
        captured = {k: torch.cat([r[k] for r in reads]) for k in reads[0]}
        for k, value in captured.items():
            data[part + k] = as_np(value)
        print("read", part, seq.shape, flush=True)
        return captured, chunks, plain

    train, _, _ = capture("train")
    gate = Binding(train, torch.as_tensor(plan["labels"], device=device))
    for k, w in gate.named_buffers():
        data[k] = as_np(w)
    _, chunks, plain = capture("test")
    ix = plan["testIndex"]
    x = raw["x"][128 + ix, data["testRow"]].copy()
    x[:, 5:13] = raw["partialpeaks"][ix, 0]
    x[:, 13:17] = 2 * table()[1::2, raw["partialchoice"][ix]].T - 1
    frozen = torch.cat(plain)
    data["base"] = as_np(frozen.index_select(1, ids))
    data["first"] = as_np(frozen.argmax(-1))
    n = len(ix)
    for key in ("active", "gated", "restored"):
        data[key] = np.empty((n, 2, 2), np.float32)
    data["kl"] = np.empty((n, 2), float)
    data["after"] = np.empty((n, 2), np.int64)
    data["maxDiff"] = np.empty((n, 2, 2), np.float32)
    paths = []
    for reply in range(2):
        x[:, -1] = 2 * reply - 1
        decisions = []
        for j, ((seq, bound), inputs, ref) in enumerate(
            zip(chunks, torch.as_tensor(x, device=device).split(16), plain, strict=True)
        ):
            sl = slice(j * 16, (j + 1) * 16)
            start = perf_counter()
            y = forward(net, block, m, "slot", inputs, seq, None)
            data["active"][sl, reply] = as_np(y.index_select(1, ids))
            active = perf_counter()
            actual, info = gated_forward(net, block, m, gate, seq, inputs, bound)
            data["gated"][sl, reply] = as_np(actual.index_select(1, ids))
            paths.append((active - start, perf_counter() - active))
            decisions.append(info)
            wanted = torch.where(info[2][:, None], y, ref)
            data["maxDiff"][sl, reply, 0] = as_np((actual - wanted).abs().amax(1))
            if not torch.equal(actual, wanted):
                raise ValueError("Unexpected gated output")
            a = ref.double().log_softmax(-1)
            kl = (a.exp() * (a - y.double().log_softmax(-1))).sum(-1)
            if kl.min() < -1e-10:
                raise ValueError("Negative KL")
            data["kl"][sl, reply] = as_np(kl.clamp_min(0))
            data["after"][sl, reply] = as_np(y.argmax(-1))
            # Replay after gating on/off and undoing an erroneous observation.
            inputs[:, -1].neg_()
            wrong = forward(net, block, m, "slot", inputs, seq, ids)
            if "wrong" not in data:
                data["wrong"] = np.empty((n, 2, 2), np.float32)
            data["wrong"][sl, reply] = as_np(wrong)
            inputs[:, -1].neg_()
            restored = forward(net, block, m, "slot", inputs, seq, None)
            data["restored"][sl, reply] = as_np(restored.index_select(1, ids))
            data["maxDiff"][sl, reply, 1] = as_np((restored - y).abs().amax(1))
            if not torch.equal(restored, y):
                raise ValueError("Write did not return")
        for key, parts in zip(
            ("scores", "cosine", "allow"), zip(*decisions, strict=True), strict=True
        ):
            result = as_np(torch.cat(parts))
            if reply:
                eq(result, data[key])
            else:
                data[key] = result
        print("both sites checked", reply, flush=True)
    eq(data["wrong"], data["active"][:, ::-1])
    eq(fingerprint(m), raw["fingerprints"][0])
    data["secondsPerPass"] = np.array(paths).reshape(2, -1, 2).sum(1)
    return data


def run(name, path, root, out, device="cuda"):
    import rtm_failure_log_read as checkpoint

    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    j = d.MODELS.index(name)
    n = 8294 + j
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
    pins = [d.PINS[i] for i in (8240 + j, 8272, 8273 + j, 8293)]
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
            "layout": "512 training and 512 evaluation directives. Both replies, raw internal writes, gated writes and restored writes. Exact frozen baseline or writer over the complete vocabulary.",
        },
        data,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])
