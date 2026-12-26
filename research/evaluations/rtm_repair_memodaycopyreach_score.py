"""R9475. Distinguish changes in reliability, memory writes and final answers."""

import numpy as np
import rtm_repair_memodaycopyreach_policy as m
import rtm_repair_memodaytwinnative_data as native


def summarize(positive, labels, tick, side):
    # Unbound truth is used only after selecting the discrete confidence.
    correct = (positive[..., None] == labels).sum(-2)
    hamming = (positive[:, None] != positive[None]).sum(-1)
    site = np.arange(32) % 16
    credit = correct[tick, site, side[:, :, :, None, :]]
    changed = hamming[tick, tick[..., -1:, :], site]
    by_context = credit.reshape(*credit.shape[:-1], 2, 16).sum(-2).mean(2)
    main = (by_context[:, 0] * 3 + by_context[:, 1]) / 4
    oracle = correct.max(0)[site, side].sum(-1).mean()
    can_change = (positive.any(0) != positive.all(0)).sum() * 2
    return (
        credit.sum(-1).mean((0, 2)),
        changed.sum(-1).mean((0, 2)),
        main,
        oracle,
        can_change,
    )


def report():
    native_score = native.read(9460)["scores"][:, [0, 1, 3, 6]]
    labels = native.focus.labels(native.read(9457)["index"]).reshape(16, 16, 2)
    side = (m.prior.read(9469)["truth"][:, None] < 0).astype(int)
    tick = m.read(9474)["tick"][:, :, :, 1]
    n = len(tick)
    rng = np.random.default_rng(947501)

    def sample(count):
        return np.stack(
            [
                np.bincount(x, minlength=count)
                for x in rng.integers(count, size=(4096, count))
            ]
        ).astype(float)

    h = sample(n) / n
    c = sample(16)
    rows = []
    for model, arm in np.ndindex(2, 4):
        hits, changes, ctx, best, potential = summarize(
            native_score[model, arm] > 0, labels, tick, side
        )
        improvement = ctx[:, -1:] - ctx
        diff = improvement.sum(-1).mean(0)
        samples = np.einsum("dh,hpc,dc->dp", h, improvement, c, optimize=True)
        ci = np.quantile(samples, [0.025, 0.975], axis=0).T
        passed = np.all((diff[[2, 3, 0]] >= 1) & (ci[[2, 3, 0], 0] > 0))
        rows.append(
            (hits, changes, ctx.sum(-1).mean(0), diff, ci, best, potential, passed)
        )
    names = ("hits", "changes", "main", "gain", "ci", "best", "potential", "passed")
    out = {
        key: np.asarray(v).reshape(2, 4, *np.shape(v[0]))
        for key, v in zip(names, zip(*rows, strict=True), strict=True)
    }
    return {
        "run": 9475,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9457, 9460, 9462, 9469, 9474)],
        "arms": m.ARMS,
        "seed": 947501,
        "layout": "Model and arm. Hits and changed items vs bounded by world and reader. Main, gains and intervals average stale twins, stable and reversed weighted 3:1. Oracle maximizes site-level correct over nine ticks, potential counts ever-flippable individual items.",
    }, out


if __name__ == "__main__":
    m.io.save(m.file(9475, "score"), *report())
