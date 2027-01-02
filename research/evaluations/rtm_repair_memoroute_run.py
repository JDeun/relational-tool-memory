"""R7464–65. Freeze the unedited question state and replay both candidate worlds."""

import json
import re
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_failure_log_read as checkpoint
import rtm_repair_memoroute_data as src
import torch
from rtm_repair_apimemo_run import part
from rtm_repair_memolearn_run import pad
from rtm_repair_memolearn_tail import Tail
from rtm_repair_memolive_layer import Live
from rtm_repair_memolive_run import episode
from rtm_repair_tagbank_run import batches


def prompts(tok, runs, phrases):
    texts = []
    for i, j, lang, slip, route, rev in src.ROWS:
        lead, options = src.fields(runs[i, 2], lang, slip, rev)
        chunks = re.split("([FS])", phrases[j, lang, route])
        ids = part(tok, lead, True)
        for t in (*chunks, *options):
            if t:
                ids += part(tok, t)
        texts.append(ids)
    for a, b, c, d in zip(*[texts[j::4] for j in range(4)], strict=True):
        if not sorted(a) == sorted(b) == sorted(c) == sorted(d) or a == c or b == d:
            raise ValueError("Unmatched display or role")
    return texts


def capture(net, tok, live, d, device, ids):
    if not np.array_equal(d["rows"], src.ROWS):
        raise ValueError("Unexpected rows")
    tail = Tail(net, ids)
    N = len(src.ROWS)
    texts = [
        t
        for runs, p in zip(d["runs"], d["phrases"], strict=True)
        for t in prompts(tok, runs, p)
    ]
    neutral, lengths = pad(texts)
    logits = np.empty((2, 3, N, 2), np.float32)
    h = np.empty((2, N, tail.width), np.float32)
    errors = np.empty((2, N), np.float32)
    seen = np.zeros((2, N), int)
    for split in (0, 1):
        plan = [
            [episode(d["runs"][split, i], w, rev) for i, _, _, _, _, rev in src.ROWS]
            for w in (0, 1)
        ]
        for step, (ix, x) in enumerate(batches(texts[N * split : N * (split + 1)])):
            rec = tail.collect(x.to(device))
            h[split, ix] = rec["h"].cpu().numpy()
            logits[split, 0, ix] = rec["logits"].cpu().numpy()
            for w in (-1, 0, 1):
                z = rec["h"] if w < 0 else live(rec["h"], [plan[w][i] for i in ix])
                scores = tail.project(tail.replay(z, rec["skip"], rec["aux"]))
                if w < 0:
                    errors[split, ix] = (
                        (scores - rec["logits"]).abs().amax(1).cpu().numpy()
                    )
                else:
                    logits[split, w + 1, ix] = scores.cpu().numpy()
            seen[split, ix] += 1
            if step % 50 == 0:
                print("split", split, "rows", seen.sum(), flush=True)
    if not np.all(seen == 1) or errors.max() > 0.003:
        raise ValueError("Incomplete or divergent replay")
    return {
        "neutral": neutral,
        "tokens": lengths,
        "h": h,
        "logits": logits,
        "replayError": errors,
    }


@torch.no_grad()
def run(name, path, root, out, device="cuda"):
    start = perf_counter()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    j = src.MODELS.index(name)
    n = 7464 + j
    dest = out / src.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    d = src.io.load(root / src.DEST.name, src.PINS[7463])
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
            "sources": [src.PINS[k] for k in (7463, 6899 + j)],
            "name": name,
            "device": device,
            "hardware": torch.cuda.get_device_name() if device == "cuda" else "CPU",
            "revision": rev,
            "ids": ids,
            "prefix": prefix,
            "mapped": mapped,
            "torch": str(torch.__version__),
            "seconds": perf_counter() - start,
            "forwardRows": len(raw["tokens"]),
            "forwardTokens": int(raw["tokens"].sum()),
            "layout": "Train/test unedited last token h. Native off and two replayed memory worlds per display. No route metadata fed to model.",
        },
        raw,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])
