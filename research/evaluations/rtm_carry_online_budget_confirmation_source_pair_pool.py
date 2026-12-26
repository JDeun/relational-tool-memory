"""R5681. Marginalize four independent reports with frozen per-pair RTM reads."""

import numpy as np
import rtm_carry_online_budget_confirmation_source_profile_score as old

source, check, cost = old.source, old.check, old.cost
REG = "555774dd7dcac78d19b8e42913cf895af2c744b2"
LOCK = "48047ecccb22f9cdd0c216a9834772bcebcc6ca23deef3a303a4666e90074c40"
DEST = check.ROOT / "rtm-autoresearch-5681-confirmation-source-pair_pool.json"
RAW = DEST.with_suffix(".npz")
NAMES = old.old.NAMES
ARMS = old.ARMS
CONTROLS = old.CONTROLS
GATES = ("calibratedTie", "improves", "close", "unique")


def inputs():
    source.prev.verify(old.study.DEST, old.LOCK)
    with np.load(old.study.RAW) as v:
        cases = v["cases"]
        hist = v["counts"][1]
    np.testing.assert_array_equal(cases, old.study.binding.CASES)
    # The paired sources share one reported relation. Each pair has
    # one member at each initial outcome, always the same parity.
    np.testing.assert_array_equal(hist[..., 0, :], hist[..., 1, ::-1])
    ones = hist[..., 0, 1]
    np.testing.assert_array_equal(hist.sum((-1, -2)), np.full((5, 32), 8))
    reference = cases[:, 2] ^ cases[:, 3]
    return cases, reference, np.where(cases[None, :, 3], 4 - ones, ones)


def catalog(index, cases):
    name = NAMES[index]
    path = (
        check.ROOT
        / f"rtm-autoresearch-{5678 + index}-confirmation-source-profile_live-{name}.json"
    )
    source.prev.verify(path, old.RUNS[index])
    with np.load(path.with_suffix(".npz")) as v:
        np.testing.assert_array_equal(v["arms"], old.live.ARMS)
        values = np.stack([v[f"s{i}_probabilities"][3, 0, 0] for i in range(3)])
    # Look up by the observed relation of a single pair and C0.
    table = np.array(
        [
            [old.study.binding.CASES.index((k, a, y ^ c, c)) for y in (0, 1)]
            for k, a, _, c in cases
        ]
    )
    return np.take(values, table, axis=-1)


def pool(pair, ones, n):
    if (
        pair.shape != (3, 10, 32, 2)
        or not ((pair >= 0) & (pair <= 1)).all()
        or ones.shape != (n + 1, 32)
        or ones.dtype.kind not in "iu"
        or not ((ones >= 0) & (ones <= n)).all()
        or n <= 0
    ):
        raise ValueError("Invalid count or forecast table")
    return ((n - ones) * pair[:, :, None, :, 0] + ones * pair[:, :, None, :, 1]) / n


def evaluate(pair, ones, y, previous):
    p = pool(pair, ones, 4)
    vote, oracle = cost.controls(y)
    np.testing.assert_array_equal(vote, ones / 4)
    controls = np.broadcast_to(np.stack((vote, oracle)), (3, 2, 5, 32))
    forecast = np.concatenate((p, controls), axis=1)
    s = cost.score(forecast, y)
    np.testing.assert_array_equal(s[:, -2:], previous[:, -2:])
    if (s[..., 3] < s[:, -1:, ..., 3] - 1e-12).any():
        raise ArithmeticError("Below optimal expected cost")
    mean = np.einsum("sakcpf,k->saf", s, cost.WEIGHTS) / (32 * 2)
    bulk = np.einsum("sakcpf,k->saf", previous, cost.WEIGHTS) / (32 * 2)
    tie = s[:, 0, 2, :, :, 0].mean((1, 2))
    loss = mean[..., 3]
    gain = bulk[:, 0, 3] - loss[:, 0]
    advantage = loss[:, [ARMS.index(x) for x in CONTROLS]] - loss[:, 0, None]
    flags = np.stack(
        (
            tie <= 0.251,
            gain >= 0.01,
            loss[:, 0] <= loss[:, -2] + 0.001,
            (advantage >= 0.0001).all(-1),
        ),
        axis=1,
    )
    doc = {
        "mean": mean.tolist(),
        "bulk": bulk.tolist(),
        "tie": tie.tolist(),
        "gain": gain.tolist(),
        "advantage": advantage.tolist(),
        "flags": flags.tolist(),
        "byCount": s[:, 0].mean((2, 3)).tolist(),
    }
    return doc, {"pair": pair, "probability": forecast, "scores": s, "flags": flags}


def report():
    source.prev.verify(old.DEST, LOCK)
    cases, y, ones = inputs()
    np.testing.assert_array_equal(ones, 4 * cost.controls(y)[0])
    raw = {"cases": cases, "ones": ones}
    doc = {
        "run": 5681,
        "source": LOCK,
        "registration": REG,
        "names": NAMES,
        "seeds": old.live.fusion.SEEDS,
        "arms": ARMS,
        "controls": CONTROLS,
        "prices": cost.PRICES,
        "fields": cost.FIELDS,
        "gates": GATES,
        "weights": cost.WEIGHTS.tolist(),
        "axes": {
            "pair": "seed arm case reportedAnswer",
            "probability": "seed arm dissent case",
            "scores": "seed arm dissent case price field",
            "mean": "seed arm field",
            "bulk": "seed arm field",
            "byCount": "seed dissent field",
            "flags": "seed gate",
            "advantage": "seed control",
        },
    }
    flags = []
    with np.load(old.RAW) as v:
        for i, name in enumerate(NAMES):
            doc[name], arrays = evaluate(
                catalog(i, cases), ones, y, v[name + "_scores"][:, 3]
            )
            flags.append(arrays["flags"])
            raw.update({name + "_" + k: x for k, x in arrays.items()})
    for key, result in zip(GATES, np.stack(flags).all((0, 1)), strict=True):
        doc[key] = bool(result)
    return doc, raw


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    source.store_results(
        *report(),
        DEST,
        (
            "run",
            "source",
            "registration",
            "names",
            "seeds",
            "arms",
            "controls",
            "prices",
            "fields",
            "gates",
            "weights",
        ),
    )
