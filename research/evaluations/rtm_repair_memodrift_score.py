"""R7693. Measure decisions after partial checks, separating paths and tasks."""

import numpy as np
import rtm_repair_memodrift_policy as p
from rtm_repair_memodisplay_score import target

io, PINS = p.io, p.PINS
LOCK = "d4316bb305714fc18700f6d80ec95e21e70418ca86ccd20d7d30547f267c2e3d"
COMMIT = "0dd7a058085cbc432fde2de034c5b821ceae81c5"
DEST = p.file(7693, "score")


def interval(gain):
    if gain.ndim != 2 or gain.shape[1] < 2:
        raise ValueError("Need independent paths by schedule")
    center = gain.mean()
    se = np.sqrt(gain.var(1, ddof=1).sum() / gain.shape[1]) / len(gain)
    return center + np.array([-1.96, 0.0, 1.96]) * se


def decode(vote, truth, pick):
    if vote.shape != (2, 4, 1024, 20) or not np.isin(vote, (-1, 0, 1)).all():
        raise ValueError("Missing model decisions")
    world = truth @ np.array([2, 1])
    read = pick @ np.array([2, 1])
    code = 4 * world[..., None] + read
    tables = np.stack(
        [
            np.bincount(v.ravel(), minlength=16)
            for v in code.transpose(0, 3, 1, 2).reshape(-1, *code.shape[1:3])
        ]
    )
    tables = tables.reshape(len(world), read.shape[-1], 4, 4)
    tables = tables / tables.sum((2, 3), keepdims=True)
    # Each path is reused across tasks, so first compute the uniform task and display
    # average for every possible (true state, selected state) pair.
    by_state = (
        (1 + target()[:, None, None, :, None] * vote.transpose(1, 0, 2, 3)[None]) / 2
    ).mean(3)
    return np.einsum("smtu,tubv->smbv", tables, by_state)


def evaluate(x, z):
    truth = z["truth"]
    pick = z["pick"]
    if truth.shape != (5, 512, 64, 2) or pick.shape != (5, 512, 64, 5, 2):
        raise ValueError("Expected all schedules")
    step = np.arange(64)
    np.testing.assert_array_equal(truth[:, :, step, step % 2], z["seen"])
    observed = pick[:, :, step, :, step % 2].transpose(1, 2, 0, 3)
    np.testing.assert_array_equal(
        observed, np.broadcast_to(z["seen"][..., None], observed.shape)
    )
    correct = (truth[..., None, :] == pick).all(-1)
    restore = correct.mean(1)
    total = restore.mean(1)
    overall = total.mean(0)
    difference = correct[..., 0].mean(-1) - correct[..., 2].mean(-1)
    ci = interval(difference)
    window = restore[3, 32:48].mean(0)
    segments = restore.reshape(5, 8, 8, 5).mean(2)
    response = decode(x["vote"], truth, pick)
    gain = (response[:, 0] - response[:, 2]).mean(0)
    hidden = truth[:, :, step, 1 - step % 2]
    brier = ((z["prob"] - hidden[..., None]) ** 2).mean(1)
    posterior = z["posterior"].mean(1)
    np.testing.assert_allclose(posterior.sum(-1), 1.0, atol=1.0e-12, rtol=0)
    passed = (
        overall[0] - overall[2] >= 0.01
        and ci[0] > 0
        and window[0] - window[1] >= 0.01
        and total[0, 0] > total[0, 2]
        and (gain[:, 0] >= 0.0025).all()
    )
    return {
        "restore": restore,
        "total": total,
        "overall": overall,
        "ci": ci,
        "window": window,
        "segments": segments,
        "minimum": total.min(0),
        "response": response,
        "gain": gain,
        "brier": brier,
        "posterior": posterior,
        "passed": np.array(passed),
    }


def report():
    if PINS[7692] != LOCK:
        raise ValueError("Change after commitment")
    return {
        "run": 7693,
        "registration": p.REG,
        "sources": [PINS[7689], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Schedule, time, method. Interval for hazard minus last observation stratified by schedule and clustered by trajectory. Response uses each true state as label and selected pair as adapter input. Window is first 16 decisions in the joint-to-independent shift.",
    }, evaluate(io.load(p.src.file(7689, "policy"), PINS[7689]), io.load(p.DEST, LOCK))


if __name__ == "__main__":
    io.save(DEST, *report())
