"""R5362. Measure the predictive gain for observations strictly after reply arrival."""

import json

import numpy as np
import rtm_carry_online_budget_stream_information_score as study
import torch

REG = "df904785063186e68afdaa0f7e96e16c8482ab9e"
VALUES = (
    "ac5cbf47cc88c983797fa5568fdc754fe9c21e6265c5e54fba7947a1a9049d7f",
    "61e4197d14228316fc61f32e2b1101b5b999445cd6aa52092cb116e603b8915c",
    "8533c824e0af00cbb1d2d5b432783aa9b7048e4bdff1cb025f044168f13abdb4",
    "2bea77fea6a5551bdc1e266314437f3080bbed370a8f3841038ce3ac7c743de7",
)
gate, info, prior, f = study.gate, study.info, study.prior, study.f
request = info.request
METHODS = (*info.METHODS, "first")


def answer(p, long, r1, r2):
    if not (((long > 0) & (long <= 1)).all() and ((p >= 0) & (p <= 1)).all()):
        raise ValueError("Invalid prior or conditional answer")
    with np.errstate(divide="ignore"):
        before = np.logaddexp(np.log1p(-p), np.log(p) + r1)
        after = np.logaddexp(np.log1p(-p), np.log(p) + r2)
    log = np.log(long) + after - before
    short = long * np.exp(r2 - r1)
    q = gate.pairs.posterior(p, r1)
    alt = (1 - q) * long + q * short
    if not (
        (short > 0).all() and (short <= 1 + 1e-10).all() and np.isfinite(log).all()
    ):
        raise ValueError("Impossible reply")
    np.testing.assert_allclose(log, np.log(alt), rtol=0, atol=1e-10)
    return log


def score(i, t, old, steps, flips, prob, values, log, ratio, archive):
    h, b, w, p = gate.routing_inputs(i, t, {"error": values[0]})
    x, z = values[:, t][:, h, b], log[:, t][:, h, b]
    alloc, _, _ = info.decisions(x, z, p[0])
    np.testing.assert_array_equal(alloc[6], w)
    weights = np.stack([gate.compress(h, b, a, p) for a in alloc])
    np.testing.assert_array_equal(weights[:4], archive[i, t])
    np.testing.assert_array_equal(weights[4:], old[t])
    u = steps[h, 5] + 2
    bit = (flips[h, b] & 32) != 0

    def at(k):
        a = prob[t, h, b, k]
        return answer(p[0], np.where(bit, a, 1 - a), *ratio[:, t, h, b, k])

    start = at(u)
    end = at(63)
    delta = end - start
    # Ordinary observations continue between and after the eight checks.
    total = np.zeros_like(delta)
    previous = start
    for k in range(int(u.min()) + 1, 64):
        current = at(np.maximum(k, u))
        total += current - previous
        previous = current
    err = float(abs(total - delta).max())
    assert err < 1e-10 and np.isfinite(delta).all(), err
    np.testing.assert_array_equal(delta[u == 63], 0.0)
    block = (alloc * delta).mean((-2, -1)) * 2
    np.testing.assert_allclose(block[3], delta.mean((-2, -1)), atol=1e-12, rtol=0)
    return np.column_stack((block.T, np.zeros(8))), err


def report(path=info.DEST):
    assert f.pred.sha(path) == study.PACK
    with np.load(path) as z:
        archive = z["weights"]
    panels = []
    error = 0.0
    counts = []
    empty = 0
    for i in range(4):
        data = request.pred.inputs.path(i)
        val = request.evidence.held.value.path(i)
        hist = request.evidence.path(5336 + i)
        prefix = request.path(i)
        assert f.pred.sha(val) == VALUES[i] and f.pred.sha(hist) == request.LOGS[i]
        assert f.pred.sha(prefix) == study.allocation.FILES[i]
        with (
            np.load(data) as d,
            np.load(val) as v,
            np.load(hist) as past,
            np.load(prefix) as z,
        ):
            assert (
                str(v["inputs"]) == f.pred.sha(data)
                and str(v["scores"]) == request.SCORES[i]
            )
            prob = v["values"][0]
            steps, flips = d["steps"], d["flips"]
            values, log, ratio, old = (
                z["probability"],
                z["logEvidence"],
                past["logRatio"],
                z["weights"],
            )
        empty += int((steps[:, 5] + 2 == 63).sum())
        counts.append((steps[:, 6:] <= steps[:, 5, None] + 2).sum(0).tolist())
        rows = []
        for t in range(2):
            block, err = score(
                i, t, old, steps, flips, prob, values, log, ratio, archive
            )
            error = max(error, err)
            rows.append(block)
        panels.append(np.stack(rows, axis=1))
    assert empty == 385
    blocks = np.stack(panels).reshape(4, 2, 4, 2, len(METHODS)).transpose(1, 0, 2, 3, 4)
    avg, se, ok, c = prior.simultaneous(blocks[..., :1] - blocks[..., 1:])
    assert avg.size == 32
    wins = int((ok & (avg > c * se)).sum())
    results = {}
    for e, env in enumerate(gate.risk.ENVS):
        for t, name in enumerate(f.SCHEDULES):
            row = {}
            for j, m in enumerate(METHODS[1:]):
                ix = e, t, j
                a, d = avg[ix], c * se[ix]
                row[m] = [
                    float(a),
                    float(a - d) if ok[ix] else None,
                    float(a + d) if ok[ix] else None,
                ]
            results[env + "/" + name] = row
    return {
        "run": 5362,
        "registration": REG,
        "values": VALUES,
        "weights": study.PACK,
        "logs": request.LOGS,
        "sources": study.allocation.FILES,
        "exploratory": True,
        "methods": METHODS,
        "alreadyReceived": counts,
        "emptySuffix": empty,
        "draws": prior.partial.DRAWS,
        "seeds": prior.partial.SEEDS,
        "blocks": blocks.tolist(),
        "error": error,
        "critical": c,
        "wins": wins,
        "pass": wins == 32,
        "results": results,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
