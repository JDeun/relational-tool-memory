"""R8351–52. Cache-free hidden writes after an invariant bilingual prefix."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_repair_memostill_data as d
import torch
from rtm_repair_memofollow_run import format_case
from rtm_repair_memosplit_run import fingerprint, general
from rtm_repair_memostill_layer import Reader, plan
from rtm_repair_memotwin_layer import Writer, execute

ARMS = (
    "best0",
    "best1",
    "repeat0",
    "other0",
    "other1",
    "outside0",
    "outside1",
    "soft0",
    "soft1",
)


def encode(tok, bits, conditions, language):
    def ids(s, start=False):
        return list(tok(s, add_special_tokens=start).input_ids)

    suffix = ids('\n{"rush":')
    if len(suffix) < 5:
        suffix = ids("\nTool arguments") + suffix
    sep = ids("\n")
    zero, one = ids("0"), ids("1")
    if len(sep) != 1 or len(zero) != 1 or len(one) != 1 or zero == one:
        raise ValueError("Unsupported digits or line break")
    seq, bounds = [], []
    for word, ko, group in zip(conditions, language, bits, strict=True):
        left = ids("조건\n" if ko else "Condition\n", True)
        head = left + ids(str(word))
        for row in group:
            tail = ids("\n" + format_case(ko, "", row))
            seq.append(head + tail)
            bounds.append([len(left), len(head)])
    width = max(map(len, seq))
    return (
        np.array([x + sep * (width - len(x)) + suffix for x in seq]),
        np.array(bounds),
        np.array(zero + one),
    )


@torch.no_grad()
def collect(net, tok, v, prior, device):
    eq = np.testing.assert_array_equal
    before = general(net, tok, v["general"], device)
    block = net.model.language_model.layers[int(prior["layer"])]
    writer = Writer(net.lm_head.weight.shape[-1])
    writer.load_state_dict(
        {k: torch.from_numpy(prior["slot_" + k]) for k in writer.state_dict()}
    )
    writer = writer.eval().requires_grad_(False).to(device)
    original = fingerprint(writer)
    output = {"fingerprint": original}

    def tensor(x):
        return torch.as_tensor(x, device=device)

    def baseline(part, section):
        bits = v["bits"][section]
        tokens, bounds, digits = encode(
            tok, bits, v["conditions"][section], v["language"][section]
        )
        eq(digits, prior["ids"])
        output[part + "Tokens"] = tokens
        output[part + "Bounds"] = bounds
        t, b, ids = map(tensor, (tokens, bounds, digits))
        outputs = []
        inputs = []
        for i in range(0, len(t), 16):
            ix = slice(i, i + 16)
            logits, pair = execute(net, block, t[ix], b[ix], ids)
            outputs.append(logits)
            inputs.append(pair)
        pair = torch.cat(inputs).reshape(len(bits), 8, 2, -1)
        prefix = pair[:, :, 0]
        drift = (prefix - prefix[:, :1]).abs().amax((1, 2))
        output[part + "Drift"] = drift.cpu().numpy()
        torch.testing.assert_close(drift, torch.zeros_like(drift), rtol=0, atol=0)
        output[part + "Prefix"] = prefix[:, 0].cpu().numpy()
        output[part + "Query"] = pair[:, :, 1].cpu().numpy()
        output[part + "Base"] = torch.cat(outputs).cpu().numpy().reshape(-1, 8, 2)
        print(part, tokens.shape, flush=True)
        return t, b, ids, prefix[:, 0]

    train = baseline("train", slice(0, 128))[-1]
    reader = Reader(train, tensor(prior["trainLabel"]), v["conditions"]).eval()
    t, b, ids, test = baseline("test", slice(128, None))
    scores = reader(test, reader.cross)
    output["scores"] = scores.cpu().numpy()
    slot, possible = plan(v["episode"], output["scores"][:, 0])
    output["slot"] = slot
    public = tensor((2 * v["bits"][128:] - 1).reshape(-1, 5)).float()
    known = reader.cross.repeat_interleave(8, 0)
    expected = scores[:, 0].repeat_interleave(8, 0)
    times = []
    for name in ARMS:
        start = perf_counter()
        bit = int(name[-1])
        soft = name.startswith("soft")
        if soft:
            chosen = possible[:, bit]
        else:
            k = (
                1
                if name.startswith("other")
                else 2
                if name.startswith("outside")
                else 0
            )
            chosen = slot[:, bit, k, None] == np.arange(8)
        permit = tensor(chosen).repeat_interleave(8, 0)
        values, reads = [], []
        for i in range(0, len(t), 16):
            ix = slice(i, i + 16)

            def current(pair, index=ix):
                return reader(pair[:, 0], known[index])[:, 0]

            logits, raw = execute(
                net,
                block,
                t[ix],
                b[ix],
                ids,
                current,
                writer,
                public[ix],
                permit[ix],
                not soft,
            )
            values.append(logits)
            reads.append(raw)
        torch.testing.assert_close(torch.cat(reads), expected, rtol=0, atol=1e-9)
        output[name] = torch.cat(values).cpu().numpy().reshape(-1, 8, 2)
        times.append(perf_counter() - start)
        print("test", name, round(times[-1], 3), flush=True)
    output["timing"] = np.array(times)
    eq(output["best0"], output["repeat0"])
    eq(original, fingerprint(writer))
    output["generalMax"] = np.abs(before - general(net, tok, v["general"], device)).max(
        -1
    )
    eq(output["generalMax"], 0)
    return output


def run(name, path, root, out, device="cuda"):
    import rtm_failure_log_read as checkpoint

    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    j = d.MODELS.index(name)
    n = 8351 + j
    dest = out / d.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    start = perf_counter()
    files = (d.p.p.last.previous.file(8240 + j, name), d.DEST)
    pins = [d.PINS[8240 + j], d.PINS[8350]]
    prior, v = [
        d.io.load(root / f.name, pin) for f, pin in zip(files, pins, strict=True)
    ]
    net, tok, rev, mapped = checkpoint.reader(name, path, out)
    if (
        net.training
        or any(t.requires_grad for t in net.parameters())
        or rev != json.loads((root / files[0].name).read_text())["revision"]
    ):
        raise ValueError("Frozen backbone required")
    net.to(device)
    ver = [t._version for t in net.parameters()]
    data = collect(net, tok, v, prior, device)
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
            "arms": ARMS,
            "layout": "Prefix readout before the receipts. Record all supported rules and the top opposite rule for each possible answer before grading.",
        },
        data,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])
