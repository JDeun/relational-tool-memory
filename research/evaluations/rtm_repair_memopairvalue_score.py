"""R7711. Evaluate both within-pair outcomes and the price of delaying a check."""

import numpy as np
import rtm_repair_memopairvalue_policy as p
from rtm_repair_memodrift_score import decode, interval

io, PINS = p.io, p.PINS
LOCK = "57d54d15d35782c6ce5840088300ff3f096157ac4451ec56a0827edf251be670"
COMMIT = "ca6e5c3bb57f62666f759331107d57523feb7913"
DEST = p.file(7711, "score")


def check(z):
    obs = z["observed"]
    mask = obs >= 0
    if not np.isin(obs, (-1, 0, 1)).all():
        raise ValueError("Bad response code")
    expected = np.broadcast_to(z["truth"][..., None, :], obs.shape)
    np.testing.assert_array_equal(obs[mask], expected[mask])
    np.testing.assert_array_equal(z["pick"][mask], expected[mask])
    np.testing.assert_array_equal(mask[:, :, ::2, :, 0], True)
    np.testing.assert_array_equal(mask[:, :, ::2, :, 1], z["double"])
    np.testing.assert_array_equal(mask[:, :, 1::2, :, 0], False)
    np.testing.assert_array_equal(mask[:, :, 1::2, :, 1], ~z["double"])
    q = z["values"]
    np.testing.assert_array_equal(z["double"][..., 0], q[..., 1] > q[..., 0] + 1e-12)


def evaluate(x, z):
    check(z)
    pick = z["pick"]
    truth = z["truth"]
    if truth.shape != (49, 256, 64, 2) or pick.shape != (49, 256, 64, 5, 2):
        raise ValueError("Expected 49 schedules")
    correct = truth[..., None, :] == pick
    restore = correct.all(-1).mean(1)
    parity = (correct[..., 0] == correct[..., 1]).mean(1)
    response = decode(x["vote"], truth, pick)
    paths = correct.all(-1).mean(2)
    first = restore[:, ::2].mean(1)
    second = restore[:, 1::2].mean(1)
    frequency = z["double"].mean((1, 2))
    q = z["values"]
    optimism = q.max(-1).mean((1, 2)) / 2 - paths[..., 0].mean(1)
    shifts = restore[3::7, 32:48].mean(1)

    def summarize(ix):
        pr = paths[ix]
        interval_by = np.stack(
            [interval(pr[..., 0] - pr[..., i]) for i in (1, 2, 3, 4)]
        )
        floor = (pr[..., 0] - pr[..., 2]).mean(1).min()
        gain = (response[ix, 0] - response[ix, 1]).mean(0)
        window = restore[ix][3::7, 32:48].mean((0, 1))
        passed = (
            np.all(interval_by[[0, 2], 1] >= 0.005)
            and floor >= -0.01
            and window[0] > window[1]
            and (gain[:, 1] >= 0).all()
        )
        return {
            "average": pr.mean((0, 1)),
            "ci": interval_by,
            "floor": floor,
            "gain": gain,
            "window": window,
            "passed": np.array(passed),
        }

    groups = [summarize(ix) for ix in (slice(21), slice(21, None))]
    return dict(
        restore=restore,
        parity=parity,
        first=first,
        second=second,
        frequency=frequency,
        optimism=optimism,
        shifts=shifts,
        response=response,
        **{k: np.stack([g[k] for g in groups]) for k in groups[0]},
    )


def report():
    if LOCK != PINS[7710]:
        raise ValueError("Revised sampling schedule")
    return {
        "run": 7711,
        "registration": p.REG,
        "sources": [PINS[7707], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "21 original and 28 extrapolation settings. Intervals use paired mean path differences versus each other strategy. Optimism is predicted minus realized restoration per step. Reading columns are those of R7707.",
    }, evaluate(io.load(p.src.file(7707, "policy"), PINS[7707]), io.load(p.DEST, LOCK))


if __name__ == "__main__":
    io.save(DEST, *report())
