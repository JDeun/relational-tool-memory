"""R5303. Paired family-stratified sensitivity of R5302 policy contrasts."""

import json
from pathlib import Path

import numpy as np

REG = "1ab9ef752781141b9a07a7a91e3c33031f1e50ff"
LOCK = "9c41d8df02d32f18849ee3ac6021616a04e2bf24df41c7ff56a059abad4e0c4e"
SEEDS = (530301, 530302)
DRAWS = 20000


def stats(x, draws=DRAWS):
    assert x.shape == (2, 4, 4, 2, 3, 2, 4)
    n = draws
    z = []
    for seed, a in zip(SEEDS, x, strict=True):
        counts = (
            np.random.default_rng(seed)
            .multinomial(4, [0.25] * 4, (n, 4))
            .transpose(0, 2, 1)
        )
        assert (counts.sum(1) == 4).all()
        y = counts.reshape(n, 16) @ a.reshape(16, -1) / 16
        z.append(y.reshape(n, *a.shape[2:]))
    total = x.sum((1, 2))
    mean = total / 16
    samples = np.stack(z, axis=1)
    se = samples.std(0, ddof=1)
    valid = (np.ptp(samples, axis=0) > 0) & (se > 0) & (np.ptp(x, axis=1).max(1) > 0)
    t = np.divide(abs(samples - mean), se, out=np.zeros_like(samples), where=valid)
    c = float(np.quantile(t.reshape(n, -1).max(1), 0.95, method="higher"))
    family = (total[:, None] - x.sum(1)) / 12
    repeat = (total[:, None] - x.sum(2)) / 12
    single = (total[:, None] - x.reshape(2, 16, *x.shape[3:])) / 15
    return c, {
        "mean": mean,
        "valid": valid,
        "lower": mean - c * se,
        "upper": mean + c * se,
        "dropBlock": single.min(1),
        "dropFamily": family.min(1),
        "dropRepeat": repeat.min(1),
    }


def report():
    from hashlib import sha256

    import rtm_carry_online_budget_variance_domains as domains

    names = [v.__name__ for v in domains.FAMILIES.values()]
    assert len(set(names)) == 4 and names == names[:4] * 8
    path = (
        Path(__file__).resolve().parents[1]
        / "results/rtm-autoresearch-5302-repair-midrank.json"
    )
    assert sha256(path.read_bytes()).hexdigest() == LOCK
    base = json.loads(path.read_text())
    assert base["methods"][:2] == ["internal", "direct"] and base["budgets"][1] == 0.001
    labels = ["usual", "shifted"]
    checks = ["alarm", "fourth"]
    data = np.array(
        [[base["blocks"][f"{e}/{s}/initial"] for s in checks] for e in labels]
    )[..., 2]
    assert data.shape == (2, 2, 3, 5, 16, 2)
    diff = data[:, :, :, :1] - data[:, :, :, 1:]
    x = diff.transpose(0, 4, 1, 2, 5, 3).reshape(2, 4, 4, 2, 3, 2, 4)
    c, t = stats(x)
    np.testing.assert_allclose(
        t["mean"], diff.mean(4).swapaxes(-1, -2), rtol=0, atol=1e-14
    )
    rows = {}
    for idx in np.ndindex(t["mean"].shape):
        i, j, b, r, m = idx
        name = "/".join(
            [
                labels[i],
                checks[j],
                str(base["budgets"][b]),
                str(base["rates"][r]),
                base["methods"][m + 1],
            ]
        )
        v = {k: val[idx].item() for k, val in t.items()}
        if not v["valid"]:
            v["lower"] = v["upper"] = None
        rows[name] = v
    assert len(rows) == 96
    test = [v for k, v in rows.items() if "/0.001/" in k and k.endswith("/direct")]
    assert len(test) == 8
    return {
        "run": 5303,
        "registration": REG,
        "source": LOCK,
        "exploratory": True,
        "seeds": SEEDS,
        "draws": DRAWS,
        "families": names[:4],
        "critical": c,
        "results": rows,
        "pass": all(
            v["valid"]
            and min(v[k] for k in ["lower", "dropBlock", "dropFamily", "dropRepeat"])
            > 0
            for v in test
        ),
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
