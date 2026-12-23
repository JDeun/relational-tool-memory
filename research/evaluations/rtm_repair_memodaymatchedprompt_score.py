"""R9381. Measure matched conditional readers to frozen panels and total cost per correct."""

import numpy as np
import rtm_repair_memodaymatchedprompt_qwen as m


def reference(model):
    edges, h, w, f, t = m.selection().T
    conf = m.log.read(9363)
    ctx = np.arange(64) // 4
    addr = 16 * t + ctx
    side = (conf["sign"][h, w, f, addr] < 0).astype(int)
    level = conf["level"][h, w, f, addr] - 4
    src = m.pair.read(9368)["scores"][model]
    item = np.arange(64) % 4 * 4 + edges
    ref = np.column_stack([src[k, side, level, ctx, item] for k in m.IDS])
    truth = (m.log.read(9361)["truth"][h, w, addr] < 0).astype(int)
    labels = m.pair.focus.labels(m.pair.read(9365)["index"])[
        np.arange(64), edges, truth
    ]
    return ref, labels


def compare(raw, ref, labels):
    scores = raw["scores"]
    err = abs(scores - ref).max(0)
    flips = ((scores > 0) != (ref > 0)).sum(0)
    valid = (err <= 0.001).all() and not flips.any()
    hits = (scores > 0) == labels[:, None]
    wall, cpu, peak = np.moveaxis(raw["ns"], -1, 0)
    mean = np.column_stack(
        (
            hits.sum(0),
            wall.mean(0) / 1e6,
            np.quantile(wall, 0.95, axis=0) / 1e6,
            cpu.mean(0) / 1e6,
            peak.max(0) / 2**20,
            wall.sum(0) / hits.sum(0) / 1e6,
            raw["tokens"].sum(0),
        )
    )

    def rates(h, ns):
        r = h / ns
        return r[..., :2, None] / r[..., None, :]

    ratio = rates(hits.sum(0), wall.sum(0))
    draws = np.random.default_rng(938101).integers(16, size=(4096, 16))

    def grouped(a):
        return a.reshape(16, 4, len(m.ARMS)).sum(1)[draws].sum(1)

    paired = rates(grouped(hits), grouped(wall))
    bounds = np.quantile(paired, [0.025, 0.975], axis=0).transpose(1, 2, 0)
    wins = (
        valid
        & (mean[:2, None, 0] >= mean[None, :, 0])
        & (mean[:2, None, 2] <= mean[None, :, 2])
        & (mean[:2, None, 4] <= mean[None, :, 4])
        & (bounds[..., 0] > 1)
    )
    save = np.array([wins[j, 5 + j] and mean[j, 7] < mean[5 + j, 7] for j in range(2)])
    return {
        "mean": mean,
        "ratio": ratio,
        "bounds": bounds,
        "valid": np.asarray(valid),
        "err": err,
        "flips": flips,
        "wins": wins,
        "save": save,
    }


def report():
    models = [compare(m.read(9379 + i), *reference(i)) for i in range(2)]
    return {
        "run": 9381,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9361, 9363, 9365, 9368, 9379, 9380)],
        "seed": 938101,
        "arms": m.ARMS,
        "layout": "64 calls. Correct count, mean and p95 elapsed ms, mean CPU ms, peak extra CUDA MiB, total ms per correct, total reports, unpadded tokens, padded tokens. Two throughput ratios by context.",
    }, {k: np.stack([a[k] for a in models]) for k in models[0]}


if __name__ == "__main__":
    m.io.save(m.file(9381, "score"), *report())
