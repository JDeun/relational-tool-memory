"""R8333–34. Internal reading and writing under ambiguous episodes."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_repair_memotwin_data as d
import torch
from rtm_repair_memofollow_run import format_case
from rtm_repair_memosplit_run import fingerprint, general
from rtm_repair_memotwin_layer import ARMS, Reader, Writer, execute, mask, questions


def encode(tok, bits, conditions, language):
    def ids(s, first=False):
        return list(tok(s, add_special_tokens=first).input_ids)

    suffix = ids('\n{"rush":')
    if len(suffix) < 5:
        suffix = ids("\nTool arguments") + suffix
    sep = ids("\n")
    if len(sep) != 1:
        raise ValueError("Invalid newline")
    seq, bounds = [], []
    for word, ko, group in zip(conditions, language, bits, strict=True):
        clause = ids(str(word))
        for row in group:
            left = ids(format_case(ko, "", row), True)
            seq.append(left + clause)
            bounds.append([len(left), len(left) + len(clause)])
    width = max(map(len, seq))
    tokens = np.array([a + sep * (width - len(a)) + suffix for a in seq])
    zero, one = ids("0"), ids("1")
    if len(zero) != 1 or len(one) != 1 or zero == one:
        raise ValueError("Invalid digits")
    return tokens, np.array(bounds), np.array(zero + one)


def neutral(v):
    lang = v["language"][128:]
    code = np.column_stack((lang, v["episode"], v["bits"][128:].reshape(128, -1)))
    _, idx, inv, n = np.unique(
        code, axis=0, return_index=True, return_inverse=True, return_counts=True
    )
    if len(idx) != 32 or not (n == 4).all():
        raise ValueError("Nonuniform neutral controls")
    return (
        idx,
        inv.reshape(-1),
        np.where(
            lang[idx],
            "기록에 적용된 기준을 따르세요.",
            "Follow the rule behind the recorded decisions.",
        ),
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

    idx, inv, blind = neutral(v)
    output.update(blindIndex=idx, inverse=inv)

    def run(part, s, conditions, reader=None, paths=()):
        bits = v["bits"][s]
        tokens, bounds, digits = encode(tok, bits, conditions, v["language"][s])
        eq(digits, prior["ids"])
        ids = tensor(digits)
        output[part + "Tokens"] = tokens
        output[part + "Bounds"] = bounds

        def batches(permit=None, hard=False):
            values = []
            reads = []
            for i in range(0, len(tokens), 16):
                a = slice(i, i + 16)
                extra = (
                    ()
                    if permit is None
                    else (reader, writer, public[a], permit[a], hard)
                )
                out, r = execute(net, block, t[a], b[a], ids, *extra)
                values.append(out)
                reads.append(r)
            return torch.cat(values), torch.cat(reads)

        t, b = tensor(tokens), tensor(bounds)
        off, observed = batches()
        output[part + "Base"] = off.cpu().numpy().reshape(-1, 8, 2)
        print(part, tokens.shape, flush=True)
        if part != "blind":
            for k, name in enumerate(("Mean", "Query")):
                output[part + name] = (
                    observed[:, k].cpu().numpy().reshape(len(bits), 8, -1)
                )
        if not paths:
            return observed
        y = v["episode"] if part == "test" else v["episode"][idx]
        evidence = questions(y)
        public = tensor((2 * bits - 1).reshape(-1, 5)).float()
        scores = reader(observed)
        output[part + "Scores"] = scores.cpu().numpy().reshape(-1, 8, 8)
        timing = []
        outputs = []
        for name in paths:
            start = perf_counter()
            eligible = mask(*evidence, name)
            if not eligible.any(1).all():
                raise ValueError("Empty candidate set")
            logits, score = batches(
                tensor(eligible).repeat_interleave(8, dim=0), name.startswith("hard")
            )
            torch.testing.assert_close(score, scores, rtol=0, atol=1e-9)
            outputs.append(logits.cpu().numpy().reshape(-1, 8, 2))
            timing.append(perf_counter() - start)
            print(part, name, round(timing[-1], 3), flush=True)
        output[part + "Timing"] = np.array(timing)
        output[part + "Logits"] = np.stack(outputs, axis=2)
        return observed

    train = run("train", slice(128), v["conditions"][:128])
    reader = Reader(train, tensor(prior["trainLabel"]).long()).eval()
    run("test", slice(128, None), v["conditions"][128:], reader, ARMS)
    run("blind", idx + 128, blind, reader, ARMS[:2])
    eq(output["testLogits"][:, :, 0], output["testLogits"][:, :, 2])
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
    n = 8333 + j
    dest = out / d.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    start = perf_counter()
    files = (d.p.last.previous.file(8240 + j, name), d.DEST)
    pins = [d.PINS[8240 + j], d.PINS[8332]]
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
            "layout": "One, two, zero or stale confirmations, branches ungraded. Neutral cases compacted by identical public inputs.",
        },
        data,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])
