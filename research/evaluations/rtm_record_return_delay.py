"""R1029. Attribute net loss to early and later post-return decisions."""

import numpy as np
import rtm_record_episode_internal as task
import torch


def split(phase, code):
    returned = phase == code
    assert np.all(np.diff(returned.astype(int), axis=-1) >= 0)
    early = returned & (returned.cumsum(-1) <= 4)
    return early, returned & ~early


def diagnose(phase, code, loss, weight, shift):
    pieces = []
    groups = []
    for mask in split(phase, code):
        n = mask.sum((-1, -2))
        assert np.all(n > 0)
        s = (loss * mask).sum((-1, -2))
        groups.append((s, n))
        pieces.append(
            {
                "n": int(n.sum()),
                "meanLoss": float(s.sum() / n.sum()),
                "sumLoss": float(s.sum()),
                "meanDiscount": float(weight[mask].mean()),
                "endpointDistance": float(np.abs(shift[mask]).mean()),
                "resetGain": float(s.sum() / loss.size),
            }
        )

    def gaps(a, b, c, d):
        return np.stack([a / b - c / d, (a - c) / loss.size], -1)

    point = gaps(*(v.sum() for pair in groups for v in pair))
    rng = np.random.default_rng(102901)
    samples = []
    for _ in range(100):
        ix = (
            np.arange(2)[None, :, None, None],
            np.arange(4)[None, None, :, None],
            rng.integers(8, size=(500, 2, 4, 8)),
        )
        samples.append(gaps(*(v[ix].sum((1, 2, 3)) for pair in groups for v in pair)))
    bounds = np.quantile(np.concatenate(samples), [0.025, 0.975], axis=0).T
    net = pieces[0]["sumLoss"] + pieces[1]["sumLoss"]
    return {
        "early": pieces[0],
        "late": pieces[1],
        "lossGap": float(point[0]),
        "lossGapBounds": bounds[0].tolist(),
        "contributionGap": float(point[1]),
        "contributionBounds": bounds[1].tolist(),
        "netLoss": net,
        "concentrated": bool(net > 0 and np.all(bounds[:, 0] > 0)),
    }


def report():
    _, p, w, _, _, y, phase, key = task.pairs.inputs()
    assert key == task.PRIOR
    loss = (p["conditional"] - y) ** 2 - (p["apply"] - y) ** 2
    shift = p["ignore"] - p["apply"]
    delta = w["conditional"] * shift
    np.testing.assert_allclose(
        delta * (2 * (p["apply"] - y) + delta), loss, rtol=0, atol=1e-12
    )
    outputs = {
        k: diagnose(phase, code, loss, w["conditional"], shift)
        for k, code in (("rule", 3), ("inspection", 4))
    }
    return {
        "run": 1029,
        "source": key,
        "newTargets": 0,
        "heldTargets": int(y.size),
        "results": outputs,
        "concentrated": outputs["rule"]["concentrated"],
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    task.b.decoder.print_report(report())
