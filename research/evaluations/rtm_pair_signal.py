"""R845. Exact paired risk when an observed signal can misstate record provenance."""

import numpy as np
import rtm_pair_counterfactual as pair

RATES = (0.0, 0.01, 0.05, 0.10, 0.20, 0.35, 0.50)


def weight(r, signal, error):
    assert 0 <= error <= 0.5 and np.all((r > 0) & (r < 1))
    likelihood = np.where(signal, 1 - error, error)
    return r * likelihood / (r * likelihood + (1 - r) * (1 - likelihood))


def threshold(ignore, correct, opposite):
    slope = float((opposite - correct).mean())
    assert slope > 0
    root = float((ignore - correct).mean() / slope)
    np.testing.assert_allclose(ignore.mean(), correct.mean() + slope * root, rtol=0, atol=1e-12)
    return root


def score(pairs, y, novel):
    prior, off, on, r = np.moveaxis(pairs, 2, 0)
    flag = np.arange(2, dtype=bool).reshape(1, 2, 1, 1, 1, 1)
    target = y[:, None, :, None, None, :]

    def loss(p):
        return (p - target) ** 2

    ignore = loss(prior)
    correct = loss(np.where(flag, on, off))
    opposite = loss(np.where(flag, off, on))

    def unseen(x):
        return np.swapaxes(x, 1, 2)[novel]

    masks = {"all": lambda x: x, "matched": lambda x: x[:, 1], "mismatched": lambda x: x[:, 0], "novel": unseen}
    roots = {k: threshold(f(ignore), f(correct), f(opposite)) for k, f in masks.items()}
    rows = []
    for error in RATES:
        hard = correct + error * (opposite - correct)

        def forecast(signal, error=error):
            return off + weight(r, signal, error) * (on - off)

        soft = (1 - error) * loss(forecast(flag)) + error * loss(forecast(~flag))
        if error in (0, 0.5):
            np.testing.assert_allclose(soft, ignore if error else correct, atol=1e-12, rtol=0)
        comparisons = {}
        for name, arm in (("hard", hard), ("ignore", ignore)):
            delta = arm - soft
            blocks = delta.mean(1).reshape(4, 4, 8, -1).mean((2, 3))
            comparisons[name] = {
                "gain": float(delta.mean()),
                "bounds": pair.audit.bootstrap(blocks),
                "novel": float(unseen(delta).mean()),
            }
        ok = (
            all(c["gain"] >= 0.0005 and c["bounds"][0] > 0 for c in comparisons.values())
            and comparisons["ignore"]["novel"] >= 0
        )
        rows.append(
            {
                "error": error,
                "hard": float(hard.mean()),
                "ignore": float(ignore.mean()),
                "soft": float(soft.mean()),
                "comparisons": comparisons,
                "pass": bool(ok) if error in (0.1, 0.2) else None,
            }
        )
    return {
        "run": 845,
        "newTargets": 0,
        "heldTargets": y.size,
        "simulatedNoise": True,
        "breakEven": roots,
        "rows": rows,
        "pass": all(r["pass"] for r in rows if r["pass"] is not None),
    }


if __name__ == "__main__":
    pair.b.decoder.print_report(score(*pair.load()))
