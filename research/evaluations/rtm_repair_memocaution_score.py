"""R7699. Paired path losses and costs of conservative transfer."""

import numpy as np
import rtm_repair_memocaution_policy as p
from rtm_repair_memodrift_score import decode

io, PINS = p.io, p.PINS
LOCK = "5635cc571befd636fef2a9139be3d0de312faaaede642db56d3c0ffd97da44ab"
COMMIT = "4f97c1fd6883c1aa5947f12c8e5c049a76c7917e"
DEST = p.file(7699, "score")


def summarize(correct, switch):
    path = correct.mean(2)
    restore = correct.mean(1)
    total = path.mean(1)
    delta = path - path[:, :, 2:3]
    se = delta.std(1, ddof=1) / np.sqrt(path.shape[1])
    by = delta.mean(1)
    count = switch.sum((1, 2))
    win = (switch & correct).sum((1, 2))
    acc = np.divide(win, count, out=np.zeros_like(count, dtype=float), where=count > 0)
    return {
        "restore": restore,
        "total": total,
        "average": total.mean(0),
        "delta": by,
        "se": se,
        "worst": by.min(0),
        "freq": switch.mean((1, 2)),
        "counts": count,
        "conditional": acc,
        "window": restore[3::7, 32:48].mean(1),
    }


def evaluate(x, z):
    truth = z["truth"]
    pick = z["pick"]
    if pick.shape != (21, 256, 64, 5, 2) or truth.shape != (21, 256, 64, 2):
        raise ValueError("Missing trials")
    correct = (pick == truth[..., None, :]).all(-1)
    switch = (pick != pick[..., 2:3, :]).any(-1)
    np.testing.assert_array_equal(switch, z["change"][..., None] > p.CUTS + 1.0e-12)
    stats = summarize(correct, switch)
    response = decode(x["vote"], truth, pick)
    gain = (response[:, 0] - response[:, 2]).mean(0)
    w = stats["worst"]
    a = stats["average"]
    passed = (
        w[0] - w[1] >= 0.005
        and w[0] >= -0.01
        and a[0] - a[2] >= 0.01
        and a[0] - a[1] >= -0.01
        and (gain[:, 0] > 0).all()
    )
    return dict(**stats, response=response, gain=gain, passed=np.array(passed))


def report():
    if LOCK != PINS[7698]:
        raise ValueError("Changed confidence policies")
    return {
        "run": 7699,
        "registration": p.REG,
        "sources": [PINS[7689], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "21 schedules in increasing marginal rate. Differences versus holding use path-level paired standard errors. Conditional accuracy stored as zero for zero switches, interpret only with counts.",
    }, evaluate(io.load(p.src.file(7689, "policy"), PINS[7689]), io.load(p.DEST, LOCK))


if __name__ == "__main__":
    io.save(DEST, *report())
