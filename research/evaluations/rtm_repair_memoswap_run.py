"""R7470–71. Swap headers without changing a single token count."""

import json
import re
import sys
from functools import cache
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_failure_log_read as checkpoint
import rtm_repair_memoswap_data as src
import torch
from rtm_repair_apimemo_run import part as tokenize
from rtm_repair_memolearn_run import pad
from rtm_repair_memolearn_tail import Tail
from rtm_repair_memolive_layer import Live
from rtm_repair_memolive_run import episode
from rtm_repair_tagbank_run import batches


def prompts(tok, d):
    @cache
    def encode(t, first=False):
        return tokenize(tok, t, first)

    normal, swap, ask = [], [], []
    for i, j, lang, slip, route, rev in src.ROWS:
        a, b, options = src.headers(d["runs"][i, 2], lang, slip, rev)
        chunks = re.split("([FS])", d["phrases"][j, lang, route])
        suffix = [x for t in (*chunks, *options) if t for x in encode(t)]
        old, new = encode(a, True), encode(b, True)
        if (
            sorted(old) != sorted(new)
            or sum(u != v for u, v in zip(old, new, strict=True)) != 2
        ):
            raise ValueError("Headers must exchange only two token positions")
        normal.append(old + suffix)
        swap.append(new + suffix)
    for j, lang, r, rev in np.ndindex(4, 2, 2, 2):
        q = src.question(d["phrases"][j, lang, r], lang, rev)
        ask.append([x for k, t in enumerate(q) for x in encode(t, k == 0)])
    if any(sorted(a) != sorted(b) for a, b in zip(ask[::2], ask[1::2], strict=True)):
        raise ValueError("Unbalanced source probes")
    return normal, swap, ask


def capture(net, tok, live, d, device, ids):
    if not np.array_equal(d["rows"], src.ROWS):
        raise ValueError("Unexpected rows")
    tail = Tail(net, ids)
    n = len(src.ROWS)
    normal, swap, ask = prompts(tok, d)
    neutral, lengths = pad(normal + swap + ask)
    logits = np.empty((3, n, 2), np.float32)
    h = np.empty((n, tail.width), np.float32)
    errors = np.empty(n, np.float32)
    seen = np.zeros(n + len(ask), int)
    plan = [
        [episode(d["runs"][i], w, rev) for i, _, _, _, _, rev in src.ROWS]
        for w in (0, 1)
    ]
    for step, (ix, x) in enumerate(batches(swap)):
        rec = tail.collect(x.to(device))
        h[ix] = rec["h"].cpu().numpy()
        logits[0, ix] = rec["logits"].cpu().numpy()
        for w in (-1, 0, 1):
            z = rec["h"] if w < 0 else live(rec["h"], [plan[w][i] for i in ix])
            scores = tail.project(tail.replay(z, rec["skip"], rec["aux"]))
            if w < 0:
                errors[ix] = (scores - rec["logits"]).abs().amax(1).cpu().numpy()
            else:
                logits[w + 1, ix] = scores.cpu().numpy()
        seen[ix] += 1
        if step % 20 == 0:
            print("rows", seen.sum(), flush=True)
    answers = np.empty((len(ask), 2), np.float32)
    for ix, x in batches(ask):
        answers[ix] = tail.collect(x.to(device))["logits"].cpu().numpy()
        seen[n + ix] += 1
    if not np.all(seen == 1) or errors.max() > 0.003:
        raise ValueError("Incomplete or divergent replay")
    return {
        "neutral": neutral,
        "tokens": lengths,
        "h": h,
        "logits": logits,
        "replayError": errors,
        "ask": answers.reshape(4, 2, 2, 2, 2),
    }


@torch.no_grad()
def run(name, path, root, out, device="cuda"):
    start = perf_counter()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    j = src.MODELS.index(name)
    n = 7470 + j
    dest = out / src.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    d = src.io.load(root / src.DEST.name, src.PINS[7469])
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

    if versions != [t._version for t in params] or not all(
        np.isfinite(x).all() for x in raw.values()
    ):
        raise ValueError("Changed parameters or nonfinite trace")
    src.io.save(
        dest,
        {
            "run": n,
            "registration": src.REG,
            "sources": [src.PINS[k] for k in (7469, 6899 + j)],
            "name": name,
            "device": device,
            "hardware": torch.cuda.get_device_name() if device == "cuda" else "CPU",
            "revision": rev,
            "ids": ids,
            "prefix": prefix,
            "mapped": mapped,
            "torch": str(torch.__version__),
            "seconds": perf_counter() - start,
            "forwardRows": len(raw["tokens"]) - 512,
            "forwardTokens": int(raw["tokens"][512:].sum()),
            "layout": "512 original display tokens for audit only, 512 switched-header displays, 32 source probes. Hidden and memory scores only on switched displays.",
        },
        raw,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])
