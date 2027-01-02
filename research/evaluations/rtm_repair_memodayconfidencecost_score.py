"""R9373. Quality and synchronized resource cost on matched histories."""

import numpy as np
import rtm_repair_memodayconfidencecost_qwen as m


def reference(model):
    conf = m.log.read(9363)
    selected = (conf["sign"][:24, :, :3] < 0).astype(int)
    level = conf["level"][:24, :, :3] - 4
    bank = m.pair.read(9368)["scores"][model]
    result = np.stack(
        [bank[j][selected, level, np.arange(32) % 16] for j in m.IDS], axis=3
    )
    counts = m.pair.read(9369)["hits"][model, list(m.IDS), :24, :, :3].transpose(
        1, 2, 3, 0
    )
    return result.reshape(24, 6, 3, 11, 2, 16, 16), counts


def compare(raw, ref, hits):
    scores = raw["scores"]
    t, cpu, peak = np.moveaxis(raw["ns"], -1, 0)
    err = np.abs(scores - ref).max((0, 1, 2, 4, 5, 6))
    flips = ((scores > 0) != (ref > 0)).sum((0, 1, 2, 4, 5, 6))
    valid = (
        (err <= 1e-4).all()
        and not flips.any()
        and min(t.min(), cpu.min()) > 0
        and peak.min() >= 0
    )
    axes = (0, 1, 2)

    def rates(h, ns):
        r = h / ns
        return r[..., [0, 10], None] / r[..., None, :]

    mean = np.stack(
        [
            hits.mean(axes),
            t.mean(axes) / 1e6,
            np.quantile(t, 0.95, axis=axes) / 1e6,
            cpu.mean(axes) / 1e6,
            peak.max(axes) / 2**20,
            t.sum(axes) / hits.sum(axes) / 1e3,
        ],
        axis=-1,
    )
    ratio = rates(hits.sum(axes), t.sum(axes))
    draws = np.random.default_rng(937301).integers(24, size=(4096, 24))
    paired = rates(hits.sum((1, 2))[draws].sum(1), t.sum((1, 2))[draws].sum(1))
    bounds = np.quantile(paired, [0.025, 0.975], axis=0).transpose(1, 2, 0)
    wins = (
        (mean[[0, 10], None, 0] >= mean[None, :, 0])
        & (mean[[0, 10], None, 4] <= mean[None, :, 4])
        & (bounds[..., 0] > 1)
        & valid
    )
    return {
        "mean": mean,
        "ratio": ratio,
        "bounds": bounds,
        "valid": np.asarray(valid),
        "err": err,
        "flips": flips,
        "wins": wins,
        "save": wins[1, 0],
    }


def report():
    models = [compare(m.read(9371 + i), *reference(i)) for i in range(2)]
    return {
        "run": 9373,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9363, 9368, 9369, 9371, 9372)],
        "seed": 937301,
        "arms": m.ARMS,
        "layout": "Per 512: hits, mean and p95 wall ms, CPU ms, max extra CUDA MiB, microseconds per correct. Correct per second ratios for dense and conditional vs all routes.",
    }, {k: np.stack([a[k] for a in models]) for k in models[0]}


if __name__ == "__main__":
    m.io.save(m.file(9373, "score"), *report())
