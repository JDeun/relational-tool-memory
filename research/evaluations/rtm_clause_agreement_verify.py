"""R5992. Replay the plans and check trust estimates using single-situation votes."""

import numpy as np
import rtm_clause_agreement_score as s
import rtm_clause_cost_audit as audit
import rtm_identifier_verify as replay

d = s.d


def check_estimates(v, old, raw, r):
    order = np.argsort(d.feed.shuffle())
    calibration = order[64:96].reshape(8, 4)
    check = order[96:]
    np.testing.assert_array_equal(r["choice"], np.take(v["decisions"], check, axis=3))
    for i in range(2):
        episode, relation = raw["axes"][i, 1:]
        agree = np.all(np.sign(episode) == np.sign(relation), axis=-1)
        np.testing.assert_array_equal(agree, v["agree"][i])
        np.testing.assert_array_equal(agree[check], np.repeat(r["agreement"][i], 4))
        for arm, index in enumerate((0, 4, 0, 4, 2)):
            split = arm not in (2, 3)
            margin = old["margins"][i, index]
            totals, counts = [1.0, 1.0], [0, 0]
            for n, ids in enumerate(calibration):
                if not np.all(agree[ids] == agree[ids[0]]):
                    raise ValueError("Agreement depends on order")
                group = int(split and agree[ids[0]])
                hits = 0.0
                for row, target in zip(ids, (1, -1, -1, 1), strict=True):
                    hits += (
                        2 + target * (np.sign(margin[0, row]) - np.sign(margin[1, row]))
                    ) / 2
                np.testing.assert_equal(hits / 8, v["hit"][i, arm, n])
                totals[group] += hits / 8
                counts[group] += 1
            probs = [max(0.5, totals[g] / (counts[g] + 2)) for g in (0, 1)]
            np.testing.assert_array_equal(counts, v["count"][i, arm])
            np.testing.assert_allclose(
                probs, v["reliability"][i, arm], atol=1e-12, rtol=0
            )
            conf = np.where(agree & split, probs[1], probs[0])
            for h, k in enumerate((0, 2, 4, 6)):
                direction = np.sign(margin[int(k < 3)])
                p = np.where(
                    direction > 0, conf, np.where(direction < 0, 1 - conf, 0.5)
                )
                weight = abs(2 * k - 6) / 7
                expected = weight * p + (1 - weight) * 0.5
                np.testing.assert_allclose(
                    expected, v["sender"][i, arm, h], atol=1e-12, rtol=0
                )
    for key in ("sender", "decisions"):
        np.testing.assert_array_equal(v[key][:, [0, 2]], v[key][:, [1, 3]])


def check_outcomes(r):
    gap = audit.check(*(r[k] for k in ("choice", "bit", "action", "status", "pair")))
    # Reconstruct weighted outcome frequencies without the scoring functions.
    signed = np.tile([1, -1, -1, 1], 24)
    rates = []
    for world in (1, -1, 0):
        ba = 35 + world * np.outer([-30, -10, 10, 30], signed)
        mass = np.stack([ba * 0 + 17, 70 - ba, ba, ba * 0 + 13], -1)[:, :, None, :]
        rates.append(
            np.stack(
                [
                    ((r["status"] == k) * mass).sum((2, 3, 4, 5)) / (4 * 96 * 4 * 100)
                    for k in range(4)
                ],
                -1,
            )
        )
    rates = np.stack(rates, axis=2)
    np.testing.assert_allclose(rates, r["rates"], atol=1e-12, rtol=0)
    diff = r["pair"] - r["pair"][:, :1]
    avg = diff.mean(-1)
    se = np.linalg.norm(diff - avg[..., None], axis=-1) / np.sqrt(24 * 23)
    for key, value in (("delta", avg), ("se", se), ("cost", r["pair"].mean(-1))):
        np.testing.assert_allclose(r[key], value, atol=1e-12, rtol=0)
    primary = (
        (avg[:, :, 0] >= 0.005)
        & (avg[:, :, 0] > 2 * se[:, :, 0])
        & (rates[:, :, 0, 2] + 1e-12 >= rates[:, :1, 0, 2])
    )
    stable = np.min(avg[:, :, 1:], axis=-1) >= -0.005 - 1e-12
    keep = (primary & stable)[:, [5, 6, 2]].all(-1)
    predictions = [
        np.array_equal(r["choice"][:, 0], r["choice"][:, 1]),
        (
            (avg[:, 5, 0] >= 0.005) & (rates[:, 5, 0, 2] + 1e-12 >= rates[:, 0, 0, 2])
        ).any(),
    ]
    for key, value in (
        ("primary", primary),
        ("robust", stable),
        ("keep", keep),
        ("unique", keep & primary[:, 1] & stable[:, 1]),
        ("prediction", predictions),
    ):
        np.testing.assert_array_equal(r[key], value)
    return gap


def main():
    for n, mod in ((5990, s.plan), (5991, s)):
        replay.compare(mod.DEST, d.PINS[n], mod.report()[1])
    v = d.io.load(s.plan.DEST, d.PINS[5990])
    r = d.io.load(s.DEST, d.PINS[5991])
    old = d.io.load(s.plan.source.DEST, d.PINS[5987])
    raw = d.io.load(d.DEST, d.PINS[5981])
    check_estimates(v, old, raw, r)
    gap = check_outcomes(r)
    print(
        "Checked",
        r["status"].size,
        "actions, max cost error",
        gap,
        "keep",
        r["keep"],
        "unique",
        r["unique"],
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    main()
