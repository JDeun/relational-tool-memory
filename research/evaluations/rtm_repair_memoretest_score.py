"""R7702. Separate retest and shifted-rate gates with trajectory-level uncertainty."""

from statistics import NormalDist

import numpy as np
import rtm_repair_memoretest_policy as p
from rtm_repair_memocaution_score import decode, summarize
from rtm_repair_memodrift_score import interval

io, PINS = p.io, p.PINS
LOCK = "f8d90a7b77c642028f399ed4a813591ca1f61e535d86bf01b8c09f63fedb7e7a"
COMMIT = "891246e3a3f34a9916b101af8c216ec74422dd09"
DEST = p.file(7702, "score")


def group(correct, switch, response):
    sums = summarize(correct, switch)
    path = correct.mean(2)
    gain = (response[:, 3] - response[:, 2]).mean(0)
    active = sums["counts"].sum(0)
    weighted = (correct & switch).sum((0, 1, 2))
    usage = active / np.prod(switch.shape[:3])
    precision = weighted / np.maximum(1, active)
    # Two sets of per-schedule comparisons with holding, for the two minima.
    radius = NormalDist().inv_cdf(1 - 0.05 / (4 * len(path))) * sums["se"][:, [3, 1]]
    delta = sums["delta"][:, [3, 1]]
    limits = np.stack([(delta - radius).min(0), (delta + radius).min(0)], 1)
    floor = sums["worst"]
    mean = sums["average"]
    intervals = np.stack([interval(path[..., 3] - path[..., k]) for k in (2, 1)])
    passed = (
        floor[3] - floor[1] >= 0.005
        and floor[3] >= -0.01
        and mean[3] - mean[2] >= 0.01
        and mean[3] - mean[1] >= -0.01
        and (gain[:, 0] > 0).all()
    )
    bounded = (
        limits[0, 0] - limits[1, 1] >= 0.005
        and limits[0, 0] >= -0.01
        and intervals[0, 0] >= 0.01
        and intervals[1, 0] >= -0.01
        and (gain[:, 0] > 0).all()
    )
    return {
        "floor": floor,
        "limits": limits,
        "mean": mean,
        "gain": gain,
        "usage": usage,
        "precision": precision,
        "intervals": intervals,
        "passed": np.array(passed),
        "bounded": np.array(bounded),
    }


def evaluate(x, z):
    truth = z["truth"]
    pick = z["pick"]
    if pick.shape != (49, 512, 64, 5, 2) or truth.shape != (49, 512, 64, 2):
        raise ValueError("Incorrect partition")
    np.testing.assert_array_equal(z["cuts"], p.CUTS)
    correct = (pick == truth[..., None, :]).all(-1)
    switch = (pick != pick[..., 2:3, :]).any(-1)
    np.testing.assert_array_equal(switch, z["change"][..., None] > p.CUTS + 1.0e-12)
    response = decode(x["vote"], truth, pick)
    arms = [
        group(correct[ix], switch[ix], response[ix])
        for ix in (slice(21), slice(21, None))
    ]
    path = correct.mean(2)
    stats = summarize(correct, switch)
    return dict(
        restore=stats["restore"],
        total=stats["total"],
        window=stats["window"],
        se=stats["se"],
        response=response,
        pathGain=path[..., 3] - path[..., 2],
        **{k: np.stack([a[k] for a in arms]) for k in arms[0]},
    )


def report():
    if LOCK != PINS[7701]:
        raise ValueError("Policy modified")
    return {
        "run": 7702,
        "registration": p.REG,
        "sources": [PINS[7689], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Separate original 21 and additional 28 schedules. Paired mean normal intervals versus holding and 1/2. Simultaneous normal Bonferroni bounds on deficits for 5/8 and 1/2 versus holding by partition. Bounded requires those bounds and separate mean lower limits, with point model gains.",
    }, evaluate(io.load(p.src.file(7689, "policy"), PINS[7689]), io.load(p.DEST, LOCK))


if __name__ == "__main__":
    io.save(DEST, *report())
