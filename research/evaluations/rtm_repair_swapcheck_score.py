"""R6745. Exchange paired histories, keeping each recipient's outcome law."""

import numpy as np
import rtm_repair_crossbody_score as crossed

REG = "5ca961511c5a568fe9654e6df3aa53ca902e231e"
io, PINS = crossed.io, crossed.PINS
SEED = 674501
METRICS = ("own", "swapped", "gain", "textFlip")
SOURCE = (6596, 6598, 6672, 6675, 6676, 6677)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-swapcheck-{label}.json"


DEST = file(6745, "score")


def pairs():
    rng = np.random.default_rng(SEED)
    return np.stack([rng.permutation(np.arange(k, 16, 2)) for k in range(2)]).reshape(
        2, 4, 2
    )


def metrics(margin, active, edge, pair):
    """Score one backbone. Only the history-dependent answer changes paths."""
    if (
        pair.shape != (2, 4, 2)
        or pair.dtype.kind not in "iu"
        or not np.array_equal(np.sort(pair.ravel()), np.arange(16))
        or not (pair % 2 == np.arange(2)[:, None, None]).all()
        or margin.shape != (2, 7, 18, 2, 48, 4, 2, 16)
        or margin.dtype.kind not in "if"
        or not np.isfinite(margin).all()
        or active.shape != (4, 18, 2, 48)
        or active.dtype.kind != "b"
        or not active[2].all()
        or active[3].any()
        or edge.shape != (48, 4, 2, 16)
        or not np.isfinite(edge).all()
        or np.max(np.abs(edge)) > 1 + 1e-12
    ):
        raise ValueError("Invalid frozen margins, gates, recipient weights or pairing")
    donor = np.empty(16, dtype=np.int64)
    donor[pair] = pair[..., ::-1]
    sign = np.sign(margin[:, :, 14:18]).astype(np.int8)
    for null in (sign[:, 0], sign[:, 6]):
        if np.any(null != null[..., :1]):
            raise ValueError("History-free answer depends on the path")

    # Seed, reader, style, role, ticket, condition, population, path.
    rows = []
    edge = edge.astype(np.float64, copy=False)
    for gate in active[:, 14:18]:
        choice = np.where(gate[..., None, None, None], sign, sign[:, :1])
        repair, text = choice[:, :, :, 0], choice[:, :, :, 1]
        # A zero margin splits the repair reward evenly. On text questions
        # a move into or out of a tie also changes the balanced answer.
        own = 0.61375 + 0.21375 * (repair * edge).mean((2, 3))
        other = 0.61375 + 0.21375 * (repair[..., donor] * edge).mean((2, 3))
        flip = (text != text[..., donor]).mean((2, 3))
        rows.append(np.stack((own, other, own - other, flip), -1))
    return np.stack(rows, 1)


def report():
    data = crossed.data
    pair = pairs()
    edge = crossed.targets(io.load(data.DEST, PINS[6672]))[0]
    active = io.load(crossed.policy.DEST, PINS[6677])["active"]
    if active.shape != (2, 4, 18, 2, 48):
        raise ValueError("Expected both frozen gate tables")
    rows = []
    for j, name in enumerate(data.NAMES):
        path = data.file(6675 + j, "apply-" + name)
        margin = io.load(path, PINS[6675 + j])["margin"]
        rows.append(metrics(margin, active[j], edge, pair))
    return {
        "run": 6745,
        "registration": REG,
        "seed": SEED,
        "sources": [PINS[n] for n in SOURCE],
        "heads": crossed.policy.HEADS,
        "gates": crossed.policy.GATES,
        "metrics": METRICS,
        "layout": (
            "Pair by parity, pair and member. Metric by model, seed, gate, reader, "
            "condition, population, recipient path and field. Equal means over "
            "styles 14 through 17 and 48 tickets. Only the answer is exchanged. "
            "The signed repair reward weight stays with the recipient. Literal "
            "flips compare signs including ties irrespective of correctness."
        ),
    }, {"pair": pair, "metric": np.stack(rows)}


if __name__ == "__main__":
    io.save(DEST, *report())
