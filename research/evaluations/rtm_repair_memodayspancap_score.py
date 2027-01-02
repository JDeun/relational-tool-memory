"""R9215. Paired SQL savings with a separate evaluation of downstream decisions."""

import numpy as np
import rtm_repair_memodayspancap_data as d


def effects(summary):
    results = []
    for i in range(2):
        selected = summary[..., 3 + i, :]
        base = summary[..., 1, :]
        savings = 1 - selected[..., :4] / base[..., :4]
        vs_old = 1 - selected[..., 0] / summary[..., 2, 0]
        loss = base[..., 4 + i] - selected[..., 4 + i]
        results.append(
            np.stack(
                [
                    savings[..., 0],
                    savings[..., 2],
                    savings[..., 3],
                    vs_old,
                    loss,
                    savings[..., 1],
                ],
                axis=-1,
            )
        )
    return np.stack(results, axis=-2)


def grade(raw, policy, labels):
    truth = np.where(
        policy["direction"][0, ..., None] > 0, labels[..., 0], labels[..., 1]
    )
    responses = policy["pred"][0, [0, 4]]

    def count(x):
        return (x == truth).reshape(2, 2, 32, 8).sum((1, 3))

    normal = count(responses)
    swapped = count(responses[:, ::-1])
    if np.any(abs(swapped - normal) > d.sensitivity(responses)):
        raise ValueError("Invalid action sensitivity")
    weight = raw["weight"] / 2
    wrong = (raw["decision"] != raw["change"][..., None, :]).mean(2)
    hits = (weight @ normal.T)[:, None, None, :] + (
        weight[:, None, None, :] * wrong
    ) @ (swapped - normal).T
    times = np.stack([raw["wall"], raw["cpu"]], axis=-1) / 1e3
    if not np.all(times > 0):
        raise ValueError("Nonpositive timing")
    report = np.concatenate(
        (np.stack([raw["calls"], raw["counts"]], axis=-1).mean(2), times.mean(2), hits),
        axis=-1,
    )
    main = report[:, :3].mean(1)
    primary = main.mean(0)
    effect = effects(primary)
    draw = np.random.default_rng(921505).integers(64, size=(4096, 64))
    # Avoid materializing all resampled histories at once.
    samples = np.stack([main[r].mean(0) for r in draw])
    ci = np.quantile(effects(samples), [0.025, 0.975], axis=0).transpose(1, 2, 0)
    p95 = np.quantile(times[:, :3, ..., 0], 0.95, axis=(0, 1, 2))
    passed = (
        (effect[:, :3] >= 0.05).all(1)
        & (ci[:, 1:3, 0] > 0).all(1)
        & (p95[3:] <= 1.05 * p95[1])
        & (effect[:, 4] <= 1)
    )
    return {
        "primary": primary,
        "exceptions": report[:, 3].mean(0),
        "p95": p95,
        "effect": effect,
        "ci": ci,
        "passed": passed,
        "historyLoss": effects(main)[..., 4],
    }


def report():
    return {
        "run": 9215,
        "registration": d.REG,
        "sources": [d.PINS[k] for k in (9206, 9210, 9214)],
        "arms": d.ARMS,
        "seed": 921505,
        "layout": "Calls, sites, wall and CPU microseconds, weighted internal and pooled hits per 512. Each cap vs always9 bundled: calls/wall/CPU savings, calls vs previous targeted, own hit loss vs always, sites saved vs always. Positive loss means fewer correct.",
    }, grade(d.read(9214), d.span.read(9210), d.span.pairing()[1])


if __name__ == "__main__":
    d.io.save(d.file(9215, "score"), *report())
