"""R3457–3464. Matched late-read effects and contributions by receipt status."""

import json

import numpy as np
import rtm_carry_online_budget_trial_checks as audit
import torch

trial = audit.trial
seal = trial.seal
SEEDS = (346401, 346402)
EFFECTS = ("internal", "direct", "difference", "switch")


def values(doc, y, t):
    p = doc["one"][t]
    delta = doc["two"][t] - p
    v = doc["steps"][:, 6]
    use = v > doc["steps"][:, 5] + 2
    active = use[:, None, None] & (np.arange(64) >= v[:, None, None])
    target = y[:, None]
    b = (2 * (target - p) * delta * active).mean(-1)
    a = (delta**2 * active).mean(-1)
    all_values = []
    for first, last in zip(doc["first"][:, :2, t], doc["last"][:, :2, t], strict=True):

        def diff(x, z):
            return (x - z) * (b - (x + z) * a)

        internal, direct = diff(last, first)
        switch = diff(last[0], last[1])
        out = np.stack([internal, direct, internal - direct, switch])
        assert not out[:, ~use].any()

        # Predict both from the same starting decision for the exchange test.
        def loss(x):
            return ((p + x[..., None] * delta - target) ** 2 * active).mean(-1)

        old, new = loss(first), loss(last)
        baseline = old[1] - old[0]
        check = np.stack(
            [
                old[0] - new[0],
                old[1] - new[1],
                new[1] - new[0] - baseline,
                new[1] - new[0],
            ]
        )
        np.testing.assert_allclose(out, check, rtol=0, atol=1e-15)
        all_values.append(out)
    return np.mean(all_values, 0)


def evaluate(doc, y, flips, result):
    deltas = [values(doc, y, t) for t in range(2)]
    corrected = (flips >> 5) & 1
    cases = np.stack([1 - corrected, corrected])
    blocks = []
    contributions = []
    names = []
    errors = []
    for j, env in enumerate(("usual", "shifted")):
        columns = []
        sl = slice(j * 128, (j + 1) * 128)
        for t, s in enumerate(trial.SCHEDULES):
            tag = f"{env}/{s}"
            names.append(tag)
            adv = deltas[t]
            e, w = doc["error"][t], doc["prob"][t]
            x = np.concatenate(
                [
                    audit.pairs(e[h : h + 32], adv[:, h : h + 32])
                    for h in range(sl.start, sl.stop, 32)
                ]
            )
            np.testing.assert_allclose(
                x.mean(0),
                np.concatenate(
                    [
                        trial.joint.group(
                            e[h : h + 32], adv[:, h : h + 32], w[h : h + 32]
                        )
                        for h in range(sl.start, sl.stop, 32)
                    ],
                    axis=1,
                ).mean(1),
                rtol=0,
                atol=1e-15,
            )
            columns.append(x)
            row = result["rows"][tag + "/all"]["mean"]
            errors.append(abs(x[:, 0].mean() - (row["internal"] - row["hold"])))
            split = np.einsum("hp,chp,mhp->mc", w[sl], cases[:, sl], adv[:, sl]) / 128
            errors.extend(abs(x.mean(0) - split.sum(1)))
            contributions.append(split)
        paired = np.stack(columns, 1)
        count = np.random.default_rng(SEEDS[j]).multinomial(
            32, [1 / 32] * 32, (20000, 4)
        )
        draws = (count.reshape(-1, 128) @ paired.reshape(128, 8) / 128).reshape(
            -1, 2, 4
        )
        blocks.append(np.concatenate([paired.mean(0)[None], draws]))
    both = np.concatenate(blocks, axis=1)
    full = np.column_stack((both.reshape(20001, -1), both.mean(1)))
    parts = np.concatenate(
        [np.stack(contributions), np.mean(contributions, 0)[None]]
    ).reshape(-1, 2)
    errors.extend(abs(parts.sum(1) - full[0]))
    assert full.shape == (20001, 20) and max(errors) < 1e-15
    critical, low = trial.joint.simultaneous.simultaneous(full[0], full[1:])
    labels = [f"{tag}/{k}" for tag in (*names, "average") for k in EFFECTS]
    return {
        "run": 3464,
        "seeds": SEEDS,
        "draws": 20000,
        "critical": critical,
        "maxError": float(max(errors)),
        "contrasts": {
            k: {
                "mean": float(full[0, i]),
                "confirmed": float(parts[i, 0]),
                "corrected": float(parts[i, 1]),
                "lower": None if low is None else float(low[i]),
            }
            for i, k in enumerate(labels)
        },
    }


def report():
    items, key, doc = seal.load()
    primary = json.loads(audit.PATH.read_text())
    assert key == primary["seal"]
    rows = []
    for item in items:
        v = item["version"]
        path = seal.target(v)
        assert seal.sha(path) == primary["sources"][str(v)]
        rows.append(trial.decode(item, seal.panel.b.fresh.read(path), key)[0])
    with np.load(seal.data.PATH) as f:
        out = evaluate(doc, np.concatenate(rows), f["flips"], primary)
    return {**out, "source": seal.sha(audit.PATH), "seal": key}


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
