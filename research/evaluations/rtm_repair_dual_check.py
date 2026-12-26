"""R6362. Recheck rankings using group totals and latent path counts."""

import numpy as np
import rtm_repair_dual_exact as exact
import rtm_repair_dual_utility as utility

select = utility.select
io = select.io
data = select.data
PINS = select.PINS
DEST = data.file(6362, "check")


def ranked(priority, gain, sizes):
    # Sum gains of tied items, then use their mean if the highest draw
    # falls in that tie block. Counts are exact before exponentiation.
    values, which, freq = np.unique(priority, return_inverse=True, return_counts=True)
    total = np.bincount(which, weights=gain, minlength=len(values))
    cumulative = np.cumsum(freq) / len(priority)
    distribution = np.diff(
        cumulative[:, None] ** sizes, axis=0, prepend=np.zeros((1, len(sizes)))
    )
    return (total / freq) @ distribution


def report():
    a = io.load(data.DEST, PINS[6347])
    s = io.load(select.trust.verify.score.DEST, PINS[6354])
    p = io.load(select.policy.DEST, PINS[6352])
    mass = io.load(exact.DEST, PINS[6359])["mass"].astype(float)
    z = io.load(select.DEST, PINS[6360])
    v = io.load(utility.DEST, PINS[6361])
    rebuilt = np.empty_like(v["conditional"])
    expected = np.zeros_like(v["value"])
    estimated = np.empty_like(z["current"])
    sizes = z["sizes"]
    link = a["cases"]
    truth = s["topic"][:, None, None] ^ link[:, ::-1]
    actions = p["choice"]
    flow = np.arange(64)
    for i, wrong in enumerate((2, 7, 9)):
        for h in range(64):
            latent = flow[(flow // 2) == h // 2]
            counts = mass[latent] * np.where(latent[:, None] == h, 20 - wrong, wrong)
            total = counts.sum()
            observed = total / (20 * mass.sum())
            np.testing.assert_allclose(
                observed, z["probability"][i, h], rtol=0, atol=1e-12
            )
            expected_score = p["scores"][..., latent] @ counts.sum(-1) / total
            base = z["base"][i, ..., h, :, :]
            np.testing.assert_array_equal(base, expected_score < 0)
            old = 0.0
            current = 0.0
            for b, h0 in enumerate(latent):
                for w in (0, 1):
                    prob = counts[b, w] / total
                    corrected = actions[..., h0] == truth[..., w]
                    kept = base == truth[..., w]
                    old += prob * np.where(corrected, 0.8275, 0.4)
                    current += prob * np.where(kept, 0.8275, 0.4)
            for m, j, k in np.ndindex(base.shape[:3]):
                ix = (m, j, k, h)
                y = current[m, j, k].ravel()
                priority = z["risk"][i, m, j, k, h]
                est = ranked(priority, priority, sizes) / sizes
                estimated[(i, *ix)] = est
                record = old[m, j, k].mean()
                target = y.mean() + ranked(priority, 1 - y, sizes) / sizes
                random = y.mean() + (1 - y.mean()) / sizes
                selected = np.where(z["record"][i, m, j, k, h] > est, record, target)
                row = np.stack(np.broadcast_arrays(record, target, random, selected))
                rebuilt[i, :, m, j, k, h] = row
                expected[i, :, m, j, k] += observed * row
    np.testing.assert_allclose(estimated, z["current"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(rebuilt, v["conditional"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(expected, v["value"], rtol=0, atol=1e-12)
    return {
        "run": 6362,
        "registration": select.REG,
        "sources": [PINS[k] for k in (6347, 6352, 6354, 6359, 6360, 6361)],
        "layout": "Absolute errors in expected, conditional and estimated top-check utilities.",
    }, {
        "error": np.array(
            [
                abs(expected - v["value"]).max(),
                abs(rebuilt - v["conditional"]).max(),
                abs(estimated - z["current"]).max(),
            ]
        )
    }


if __name__ == "__main__":
    io.save(DEST, *report())
