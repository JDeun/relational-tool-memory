"""R5359. Pick a check to distinguish duration hypotheses before seeing its answer."""

import argparse
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_stream_allocation as allocation
import torch

REG = "6f36ffdb67f481562dfa6d79e8d41aca9f8a2c47"
request, gate = allocation.request, allocation.gate
pairs = gate.pairs
METHODS = (
    "information",
    "resetInformation",
    "disagreement",
    "random",
    *request.METHODS,
)
ROOT = request.ROOT
DEST = ROOT / "rtm-autoresearch-5359-stream-information.npz"


def information(q, a, b):
    """Expected reduction in the variance of the binary duration indicator."""
    if not all(((x >= 0) & (x <= 1)).all() for x in (q, a, b)):
        raise ValueError("Invalid probability")
    e = (1 - q) * a + q * b
    den = e * (1 - e)
    return np.divide(
        (q * (1 - q) * (b - a)) ** 2,
        den,
        out=np.zeros_like(den, dtype=float),
        where=den > 0,
    )


def verify(q, a, b):
    error = 0.0
    direct = information(q, a, b)
    explicit = np.zeros_like(direct)
    for x, y in ((a, b), (1 - a, 1 - b)):
        prob = (1 - q) * x + q * y
        updated = np.divide(q * y, prob, out=np.zeros_like(prob), where=prob > 0)
        explicit += prob * (updated - q) ** 2
    assert ((direct >= 0) & (direct <= q * (1 - q) + 1e-12)).all()
    assert not information(q, a, a).any()
    for check in (explicit, information(1 - q, b, a)):
        error = max(error, float(abs(check - direct).max()))
    assert error < 1e-12, error
    return direct, error


def decisions(values, log, prior):
    a, b = values
    q = pairs.posterior(np.stack([prior, np.full_like(prior, 0.5)]), log[1] - log[0])
    utility, error = verify(q, a, b)
    scores = np.stack(
        [*utility, abs(a - b), np.zeros_like(a), *request.choices(values, log, prior)]
    )
    return pairs.allocation(scores), utility[0], error


def compute(folder=ROOT):
    records = []
    changes = []
    gains = []
    errors = []
    for i, lock in enumerate(allocation.FILES):
        path = request.path(i, folder)
        assert (
            request.pred.sha(path) == lock
            and request.pred.sha(request.evidence.path(5336 + i)) == request.LOGS[i]
        )
        with np.load(path) as z:
            assert str(z["registration"]) == request.REG
            values, log, expected = z["probability"], z["logEvidence"], z["weights"]
        for t in range(2):
            h, b, _, p = gate.routing_inputs(i, t, {"error": values[0]})
            w, u, err = decisions(values[:, t][:, h, b], log[:, t][:, h, b], p[0])
            np.testing.assert_array_equal(w[..., ::2] + w[..., 1::2], 1.0)
            np.testing.assert_array_equal(w[3], 0.5)
            np.testing.assert_array_equal(w[0, ..., :2], w[1, ..., :2])
            routes = np.stack([gate.compress(h, b, a, p) for a in w])
            np.testing.assert_array_equal(routes[4:], expected[t])
            np.testing.assert_array_equal(routes[:, 0].reshape(8, 8, -1).sum(-1), 16)
            selected = (w * u).reshape(8, 8, -1, 2).sum(-1)
            assert (selected[0] >= selected - 1e-15).all()
            changes.append(abs(w[:1, ..., ::2] - w[..., ::2]).mean((-1, -2)))
            gains.append(selected.mean(-1))
            records.append(routes[:4])
            errors.append(err)
    return {
        "run": 5359,
        "registration": REG,
        "sources": allocation.FILES,
        "methods": METHODS,
        "weights": np.array(records).reshape(4, 2, 4, 4, 256, 9),
        "changes": np.array(changes).reshape(4, 2, 8, 2, 4),
        "utility": np.array(gains).reshape(4, 2, 8, 2, 4),
        "errors": errors,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--folder", type=Path, default=ROOT)
    parser.add_argument("--source", type=Path, default=ROOT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    dest = args.folder / DEST.name
    if dest.exists():
        raise FileExistsError(dest)
    record = compute(args.source)
    with dest.open("xb") as out:
        np.savez_compressed(out, **record)
    print(request.pred.sha(dest), max(record["errors"]))
