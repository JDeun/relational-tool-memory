"""R7103. Combine archived source quality and a fresh imperfect intervention."""

import numpy as np
import rtm_repair_sourceaudit_policy as src
from rtm_repair_tagbank_policy import ONEPASS

io, PINS = src.io, src.PINS
DEST = src.file(7103, "score")
LOCK = "599b598dc21817c17c21220c59c4b9fecd8f9f2df6c87a8497a043f03e544772"
COMMIT = "134293aea7a7981efff6741456add564b98bbc8e"


def scenarios():
    # k good audits, f recorded first function, v uncertain pair, i returned function
    k, f, v, i = np.indices((5, 2, 2, 2)).reshape(4, -1)
    r = src.QUALITY[:, None]
    old = np.array([1, 4, 6, 4, 1])[k] * r**k * (1 - r) ** (4 - k)
    current = np.stack([r, 1 - r])
    label = np.where(f == 0, current, 1 - current)
    observed = np.where(i == 0, 1 - src.NOISE[:, None], src.NOISE[:, None])
    mass = (old * label)[:, :, None, :] * observed[None, None, :, :] / 2
    np.testing.assert_allclose(mass.sum(-1), 1, atol=1e-12, rtol=0)
    return (k, f, v, i), mass


def evaluate(obs, choice, index):
    if choice.shape != (2, 6, 11, 128) or not np.isin(choice, (-1, 0, 1)).all():
        raise ValueError("Missing reader or label conditions")
    (k, f, v, i), mass = scenarios()
    result = np.empty((2, 5, 5, 7, 2, 11, 128))
    usage = None
    for g, lng in np.ndindex(8, 2):
        rows = np.flatnonzero((index[:, 0] == g) & (index[:, 1] == lng))
        if len(rows) != 8:
            raise ValueError("Incomplete request group")
        agree = obs["agree"][g, lng, v, f, i]
        applied = obs["action"][k, agree.astype(int)]
        corrected = (1 - 2 * f[:, None]) * applied
        offset = np.where(
            corrected == 0, 4 + v[:, None], np.where(corrected == 1, 0, 2 + v[:, None])
        )
        match = offset[..., None] == np.arange(6)
        state = np.einsum("rqen,nsk->rqesk", mass, match, optimize=True)
        metrics = np.stack(
            [
                applied == 1,
                applied == -1,
                applied == 0,
                corrected == 1,
                corrected == -1,
            ],
            axis=-1,
        )
        mix = np.einsum("rqen,nsm->rqesm", mass, metrics, optimize=True)
        if usage is None:
            usage = mix
        else:
            np.testing.assert_allclose(usage, mix, rtol=0, atol=1e-12)
        vote = np.einsum("rqesk,bkmt->rqesbmt", state, choice[..., rows], optimize=True)
        live = np.einsum(
            "rqen,nt->rqet", mass, obs["liveChoice"][i][:, rows], optimize=True
        )
        vote[:, :, :, 6] = 7 * vote[:, :, :, 6] / 8 + live[..., None, None, :] / 8
        result[..., rows] = 0.5 + 0.5 * vote * (1 - 2 * index[rows, 2])
    return result, usage


def compare(rate, index, passed):
    primary = rate[0, :, 2].mean(0)

    def gap(keep):
        avg = primary[..., keep].mean(-1)
        main = avg[0, :, 2]
        ext = avg[:, :, ONEPASS]
        return main[:, None] - np.column_stack(
            (avg[1, :, 2], avg[1:, :, 2].max(0), ext[0].max(1), ext.max((0, 2)))
        )

    delta = gap(np.ones(128, bool))
    leave = np.stack([gap(index[:, 0] != g) for g in range(8)])
    accepted = passed[:, None] & (delta >= 0.01 - 1e-12) & (leave.min(0) > 1e-12)
    return {
        "mean": rate.mean(-1),
        "delta": delta,
        "leave": leave,
        "accepted": accepted,
        "both": accepted.all(0),
        "language": np.stack([primary[..., index[:, 1] == l].mean(-1) for l in (0, 1)]),
    }


def report():
    if LOCK != PINS[7102]:
        raise ValueError("Changed decisions")
    data = io.load(src.prev.DEST, PINS[7096])
    fixed = io.load(src.prev.file(7099, "policy"), PINS[7099])
    obs = io.load(src.DEST, LOCK)
    rate, usage = evaluate(obs, fixed["choice"], data["index"])
    return {
        "run": 7103,
        "registration": src.REG,
        "sources": [PINS[n] for n in (7096, 7099, 7102)],
        "methods": src.METHODS,
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Stable or reversed reliability, past quality, new probe error, policy, model, reader, ticket. Usage ends with keep, exchange, omit, correct in use, incorrect in use. OneLive retains the uncorrected record and overrides one answer. Primary context minus check alone, best other policy, best external on the candidate, best external on any policy. Reader 10 excluded from one-pair budget.",
    }, {"rate": rate, "usage": usage, **compare(rate, data["index"], fixed["passed"])}


if __name__ == "__main__":
    io.save(DEST, *report())
