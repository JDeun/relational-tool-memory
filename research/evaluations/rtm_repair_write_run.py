"""R6186–87. Write the prefix posterior as an actual input to the frozen last MLP."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_repair_triplet_fit as base
import torch
from rtm_repair_write_module import DirectionWrite

REG = "c2b77b9cf306cbdf7becdb803f6a9c3cf5fa57d0"
SOURCE = "4489209f0a2ccc48d041696de8774c7240b469fbf00bced37e85f79bcc32f291"
MODELS = {
    "qwen": (6171, "9339f7b29a260dabf217b1cf14b9f474ac157deadfdc615cceedeeb0cc77924a"),
    "gemma": (6172, "72792ebbb5ab34ce807d0f7f54ad51cb533fcb95289cac60fbac5a449030a75b"),
}
io = base.io
adapter = base.adapter
BATCH = 16


def endpoints(v, name, pre, j):
    pair = v[pre + "_pair"]
    z = v[name + "_" + pre]
    if z.shape != (2, len(pair), 2, 2):
        raise ValueError("Unexpected endpoint axes")
    return torch.from_numpy(z[j])


def counted(m, reports):
    before = torch.zeros_like(reports, dtype=torch.bool)
    return m.count(before, reports)[:, None]


def controls(w, m, ends):
    counts = torch.tensor([0, 6, 12])[:, None]
    values = m(w.x, ends, counts, w.order, hard=True)
    _, y = w.read(values)
    return y


@torch.no_grad()
def replay(m, read, ends, pair, reports):
    results = []
    controls_y = []
    damaged = []
    sample = []
    ratio = 0.0
    start = perf_counter()
    for i in range(0, len(pair), BATCH):
        sl = slice(i, i + BATCH)
        w = read(pair[sl])
        z = ends[sl]
        history = reports.clone()

        def run(history, w=w, z=z):
            u = m(w.x, z, counted(m, history), w.order)
            h, y = w.read(u)
            return u, h, y

        u, h, y = run(history)
        history[:, 0] *= -1
        _, changed, other = run(history)
        history[:, 0] *= -1
        restored, restored_h, restored_y = run(history)
        if not all(
            torch.equal(x, y2)
            for x, y2 in ((u, restored), (h, restored_h), (y, restored_y))
        ):
            raise ValueError("Correction did not reproduce states exactly")
        if not torch.isfinite(y).all() or not torch.isfinite(other).all():
            raise ValueError("Invalid replay")
        ratio = max(
            ratio, float((torch.linalg.vector_norm(u - w.x, dim=-1) / w.norm).max())
        )
        sample.append(torch.stack([h[:, 0], changed[:, 0], restored_h[:, 0]]))
        controls_y.append(controls(w, m, z))
        results.append(y)
        damaged.append(other)
    if ratio > 0.20001:
        raise ValueError("Write norm")
    y = torch.cat(results, 1)
    # Save hidden states from one row per 256. Every state is checked above.
    return {
        "seconds": perf_counter() - start,
        "ratio": ratio,
        "restored": 13 * len(pair),
    }, {
        "logits": y.numpy(),
        "control": torch.cat(controls_y, 1).numpy(),
        "changed": torch.cat(damaged, 1).numpy(),
        "states": torch.stack(sample[::16], 2).numpy(),
    }


@torch.no_grad()
def live(net, tok, read, m, ends, pair, prompts, ref, levels=(0, 6, 12)):
    # Inject using the live pre-hook tensor, never a captured replacement tensor.
    ids = np.array([np.flatnonzero(pair == j)[0] for j in (3, 4, 5)])
    rows = np.repeat(np.tile(ids, 3), 2)
    ks = np.repeat(levels, 6)
    order = torch.tensor([1.0, -1.0]).repeat(len(rows) // 2)
    strings = prompts[pair[rows], np.arange(len(rows)) % 2]
    ref = ref[ks, rows, np.arange(len(rows)) % 2]
    block = net.model.language_model.layers[-1]
    seen = []
    gaps = []
    token_ids = read(np.arange(3)).ids
    for indices, tokens in base.reader.capture.read.batches(tok, strings):

        def hook(module, args, indices=indices):
            x = args[0].clone()
            weights = torch.from_numpy(ks[indices])
            x[:, -1] = m(
                x[:, -1, None, :],
                ends[rows[indices]],
                weights,
                order[indices, None].reshape(-1, 1),
            ).squeeze(1)
            return (x, *args[1:])

        with block.mlp.register_forward_pre_hook(hook):
            logits = (
                net(input_ids=tokens, use_cache=False, logits_to_keep=1)
                .logits[:, -1, token_ids]
                .numpy()
            )
        gaps.append(np.max(np.abs(ref[indices] - logits)))
        seen.extend(indices)
    np.testing.assert_array_equal(sorted(seen), np.arange(len(rows)))
    if not np.isfinite(gaps).all() or max(gaps) > 0.001:
        raise ValueError("Live comparison failed", gaps)
    return [len(rows), float(max(gaps))]


@torch.no_grad()
def ordinary(read, m, ends, levels=(0, 6, 12)):
    w = read(np.arange(6, 30))
    clean = w.read(w.x)[1].numpy()
    out = []
    for k in levels:
        forced = w.read(m(w.x, ends[::16], torch.tensor(k), w.order))[1].numpy()
        out.append(base.fit.ordinary.measure(w.raw.numpy(), clean, forced))
    if any(x["flipCount"][1] or x["maxLogit"][1] > 0.001 for x in out):
        raise ValueError("Control changed ordinary choices")
    return {"general_" + k: np.stack([r[k] for r in out]) for k in out[0]}


def run(name, folder, root, out):
    torch.set_num_threads(4)
    n, sha = MODELS[name]
    dest = out / f"rtm-autoresearch-{n + 15}-prefix-repair-write-{name}.json"
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    src = root / f"rtm-autoresearch-{n}-prefix-repair-triplet-{name}.json"
    z = io.load(src, sha)
    meta = json.loads(src.read_text())
    v = io.load(root / "rtm-autoresearch-6185-prefix-repair-write-plan.json", SOURCE)
    a = io.load(
        root / "rtm-autoresearch-6170-prefix-repair-triplet-data.json", base.SOURCE
    )
    reader = base.reader.capture.read
    net, tok, rev, mapped = reader.reader(name, folder, out)
    if (
        rev != meta["revision"]
        or net.training
        or any(p.requires_grad for p in net.parameters())
    ):
        raise ValueError("Changed checkpoint")
    versions = [p._version for p in net.parameters()]

    def read(ids):
        idx = ids[:, None] * 2 + np.arange(2)
        return adapter.TwoWrites(
            net, name, {k: z["capture_" + k][idx] for k in base.reader.FIELDS}, meta
        )

    results = []
    details = []
    reports = torch.from_numpy(v["reports"])
    for j, seed in enumerate(base.SEEDS):
        info = {"seed": seed}
        saved = {}
        m = DirectionWrite(
            torch.from_numpy(z["directions"][j]), torch.from_numpy(v["posterior"])
        )
        for pre in base.PREFIX:
            ends = endpoints(v, name, pre, j)
            pair = v[pre + "_pair"]
            np.testing.assert_array_equal(pair, a[pre + "_pair"])
            report, arrays = replay(m, read, ends, pair, reports)
            report["live"] = live(
                net, tok, read, m, ends, pair, a["prompts"], arrays["logits"]
            )
            report["baselineGap"] = float(
                np.max(
                    np.abs(arrays["control"][[1, 2]] - z[pre + "_logits"][j, [3, 0]])
                )
            )
            if report["baselineGap"] > 0.001:
                raise ValueError("Replay differs from original")
            info[pre] = report
            saved.update({pre + "_" + k: x for k, x in arrays.items()})
            if pre == "two":
                saved.update(ordinary(read, m, ends))
            print("replayed", seed, pre, flush=True)
        results.append(saved)
        details.append(info)
    if [p._version for p in net.parameters()] != versions or any(
        p.grad is not None for p in net.parameters()
    ):
        raise ValueError("Backbone changed")
    io.save(
        dest,
        {
            "run": n + 15,
            "registration": REG,
            "sources": [SOURCE, base.SOURCE, sha],
            "name": name,
            "revision": rev,
            "mapped": mapped,
            "details": details,
            "layout": "Seed, count 0..12, held observation, display order, A/B. Controls reversed/off/original. Changed flips one actual agreement bit. States clean, damaged and restored at stride 256. All restores checked before reduction. Live checks each of three operations at counts 0,6,12 for both orders.",
        },
        {k: np.stack([r[k] for r in results]) for k in results[0]},
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(x) for x in sys.argv[2:]))
