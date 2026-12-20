"""R6201–02. Run all 33 write strengths through each frozen backbone."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_repair_write_run as replay
import torch

base = replay.base
io = base.io
REG = "786d1bee237c83f65c01b86a904b50cecb5ae5bb"
PLAN = "a2354dec24b80cda153b5715dc3ed586359d6f6c51ae9a3680cd8107f0413a39"
LIVE = (4, 16, 28)


class Strength(replay.DirectionWrite):
    levels = 33


@torch.no_grad()
def sweep(m, read, ends, pair):
    strengths = torch.arange(m.levels)[:, None]
    rows = []
    ratio = 0.0
    start = perf_counter()
    for lo in range(0, len(pair), 8):
        sl = slice(lo, lo + 8)
        w = read(pair[sl])
        u = m(w.x, ends[sl], strengths, w.order)
        ratio = max(
            ratio, float((torch.linalg.vector_norm(u - w.x, dim=-1) / w.norm).max())
        )
        rows.append(w.read(u)[1])
    y = torch.cat(rows, 1)
    if not torch.isfinite(y).all() or ratio > 0.20001:
        raise ValueError("Invalid logits or norm")
    return {"seconds": perf_counter() - start, "ratio": ratio}, y.numpy()


def run(name, folder, root, out):
    torch.set_num_threads(4)
    n, sha = replay.MODELS[name]
    dest = out / f"rtm-autoresearch-{n + 30}-prefix-repair-scale-{name}.json"
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    plan = io.load(root / "rtm-autoresearch-6200-prefix-repair-scale-plan.json", PLAN)
    src = root / f"rtm-autoresearch-{n}-prefix-repair-triplet-{name}.json"
    z = io.load(src, sha)
    meta = json.loads(src.read_text())
    v = io.load(
        root / "rtm-autoresearch-6185-prefix-repair-write-plan.json", replay.SOURCE
    )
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
        return replay.adapter.TwoWrites(
            net, name, {k: z["capture_" + k][idx] for k in base.reader.FIELDS}, meta
        )

    results = []
    details = []
    for j, seed in enumerate(base.SEEDS):
        info = {"seed": seed}
        saved = {}
        m = Strength(
            torch.from_numpy(z["directions"][j]), torch.from_numpy(plan["strength"])
        )
        for pre in base.PREFIX:
            ends = replay.endpoints(v, name, pre, j)
            pair = v[pre + "_pair"]
            np.testing.assert_array_equal(pair, a[pre + "_pair"])
            report, y = sweep(m, read, ends, pair)
            report["live"] = replay.live(
                net, tok, read, m, ends, pair, a["prompts"], y, LIVE
            )
            report["baselineGap"] = float(
                np.max(np.abs(y[-1] - z[pre + "_logits"][j, 0]))
            )
            if report["baselineGap"] > 0.001:
                raise ValueError("Endpoint")
            info[pre] = report
            saved[pre + "_logits"] = y
            if pre == "two":
                saved.update(replay.ordinary(read, m, ends, (0, 16, 32)))
            print("swept", seed, pre, flush=True)
        results.append(saved)
        details.append(info)
    if [p._version for p in net.parameters()] != versions or any(
        p.grad is not None for p in net.parameters()
    ):
        raise ValueError("Backbone changed")
    io.save(
        dest,
        {
            "run": n + 30,
            "registration": REG,
            "sources": [PLAN, replay.SOURCE, base.SOURCE, sha],
            "name": name,
            "revision": rev,
            "mapped": mapped,
            "details": details,
            "live": LIVE,
            "layout": "Seed, write strength index 0..32, held observation, display order, A/B. Full model checks at three interior levels. General measures for strengths 0, 16 and 32.",
        },
        {k: np.stack([r[k] for r in results]) for k in results[0]},
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(x) for x in sys.argv[2:]))
