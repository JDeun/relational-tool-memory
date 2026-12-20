"""R6192. Independent signal, response, reconstruction and lower-bound checks."""

import numpy as np
import rtm_identifier_verify as replay
import rtm_repair_write_detail as detail
import rtm_repair_write_signal as signal

score = detail.score
actions = score.actions
correction = detail.correction
prior = score.prior
plan = score.plan
PINS = plan.PINS
io = plan.io
eq = np.testing.assert_array_equal
close = np.testing.assert_allclose


def limit(weight, match):
    # Reproduce the optimal risk using an independent recursion on agreement
    # counts and a normalized posterior of the two conventions.
    prob = weight[:, 1].sum(1) / weight.sum((1, 2))
    counts = np.ones(1)
    for _ in range(12):
        counts = np.pad(counts * match, (1, 0)) + np.pad(counts * (1 - match), (0, 1))
    # Perfect agreement makes interior k impossible. They carry zero mass.
    mass = counts + counts[::-1]
    ratio = np.divide(counts, mass, out=np.full_like(counts, 0.5), where=mass > 0)
    y = ratio[:, None] * prob + (1 - ratio[:, None]) * (1 - prob)
    best = np.minimum(np.minimum(y, 1 - y), 0.14)
    suffix = (counts + counts[::-1]) @ best @ weight.sum((1, 2)) / 2
    return (0.14 * 12 + 52 * suffix) / 64


def check_model(i, v, a, x):
    old, _ = plan.base.base.fitted(i)
    z, meta = actions.run(i)
    eq([m["seed"] for m in meta["details"]], plan.fit.SEEDS)
    for pre in plan.COHORTS:
        endpoints = signal.endpoints(a, pre, old)
        close(v[plan.MODELS[i] + "_" + pre], endpoints, atol=2e-6, rtol=0)
        initial = z[pre + "_logits"]
        changed = z[pre + "_changed"]
        controls = z[pre + "_control"]
        close(controls[:, 1], old[pre + "_logits"][:, 3], atol=0.001, rtol=0)
        close(controls[:, 2], old[pre + "_logits"][:, 0], atol=0.001, rtol=0)
        close(changed, initial[:, v["damaged"]], atol=0.001, rtol=0)
        eq(z[pre + "_states"][:, 0], z[pre + "_states"][:, 2])
        raw = ((initial[..., 0] - initial[..., 1]) @ np.array([0.5, -0.5])).swapaxes(
            1, 2
        )
        close(raw, x[pre + "_score"][:, i], atol=1e-12, rtol=0)
        control = (
            (controls[..., 0] - controls[..., 1]) @ np.array([0.5, -0.5])
        ).swapaxes(1, 2)
        y = x[pre + "_action"][:, i]
        threshold = np.log(0.86 / 0.14)
        for j, margin in enumerate(
            (
                raw,
                control[..., [0] * 6 + [1] + [2] * 6],
                control[..., 2, None],
                control[..., 1, None],
            )
        ):
            expected = np.where(np.abs(margin) < threshold, 2, margin >= 0)
            eq(y[:, j], np.broadcast_to(expected, raw.shape))


def verify(v, x, z, c, d):
    s = io.load(prior.source.DEST, PINS[6175])
    t = io.load(prior.DEST, PINS[6181])
    eq(v["damaged"], [1, *range(12)])
    close(v["posterior"], 1 / (1 + (13 / 37) ** (2 * np.arange(13) - 12)), atol=1e-14)
    close(z["avg"], (z["primary"][:, 0] + z["primary"][:, 1]) / 2)
    close(z["primary"][..., 5:, :], t["value"][0, ..., :3])
    for h, pre in enumerate(plan.COHORTS):
        for j, i in np.ndindex(2, 2):
            match = t[pre + "0match"][j, i, 0]
            floor = limit(s[pre + "_weight"] / 3, match)
            close(d["floor"][h, j, i], floor, atol=1e-12, rtol=0)
            per = z["primary"][h, :, j, i, :, -1]
            avg = per.mean(0)
            better = avg[[5, 7, 8, 9, 10]].min() - avg[0]
            strength = (np.abs(x[pre + "_delta"][j, i]) > 0.001).mean()
            rules = [
                per[:, 0].max() <= 0.13,
                avg[0] - avg[5] <= 0.005,
                per[1, 2] - per[1, 0] >= 0.1,
                strength >= 0.05,
                c["controls"][h, j, i].all(),
            ]
            eq(rules, d["flags"][h, j, i])
            assert d["distinct"][h, j, i] == (all(rules) and better >= 0.005)
            close(
                z["primary"][h, :, j, i, 2, -1],
                (
                    0.14 * 12
                    + 52
                    * (
                        np.array(
                            [
                                t[pre + str(k) + "ignore"][j, i, 0] @ [1, 0.04]
                                for k in (0, 1)
                            ]
                        )
                    )
                )
                / 64,
                atol=1e-12,
            )
    print(
        "Maximum audit gap",
        z["error"].max(),
        "passed",
        d["passed"].sum(),
        "distinct",
        d["distinct"].sum(),
    )


def main():
    mods = (
        (6185, plan),
        (6188, actions),
        (6189, score),
        (6190, correction),
        (6191, detail),
    )
    for n, m in mods:
        replay.compare(m.DEST, PINS[n], m.report()[1])
    v, x, z, c, d = [io.load(m.DEST, PINS[n]) for n, m in mods]
    a = io.load(plan.data.DEST, PINS[6170])
    for i in range(2):
        check_model(i, v, a, x)
    verify(v, x, z, c, d)


if __name__ == "__main__":
    main()
