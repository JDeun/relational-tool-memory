"""R6788. Shared-gate ceiling and the fewest necessary internal action changes."""

import numpy as np
import rtm_repair_cautious_data as new
import rtm_repair_crossbody_score as old
import rtm_repair_gatehold_data as previous

io, PINS = old.io, old.PINS
REG = "83be1a55098d851996610e98bb6dae0f102a192b"
TARGET = 0.01
EPS = 1e-12
N = 8 * 48 * 16
DIRECT = ("linear", "tanh", "tangent", "tangentFit")


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-ceiling-{label}.json"


DEST = file(6788, "bound")


def limit(a, d, e):
    """An oracle can enable both or neither, even after seeing the utility."""
    a, d, e = np.broadcast_arrays(a, d, e)
    if (
        not np.isin(a, [-1, 0, 1]).all()
        or not np.isin(d, [-1, 0, 1]).all()
        or not np.isfinite(e).all()
        or (abs(e) > 1 + EPS).any()
        or a.shape[-1] < 1
    ):
        raise ValueError("Expected signed actions and bounded finite rewards")
    good = 0.21375 * np.maximum((a - d) * e, 0.0)
    best = 0.21375 * (abs(e) - d * e)
    upper = good.mean(-1)
    extra = np.maximum(best - good, 0.0)
    gain = np.sort(extra, axis=-1)[..., ::-1].cumsum(-1) / a.shape[-1]
    curve = np.concatenate((upper[..., None], upper[..., None] + gain), axis=-1)
    needed = (curve < TARGET - EPS).sum(-1)
    return {
        "upper": upper,
        "needed": needed,
        "revised": best.mean(-1),
        "disagree": (a != d).mean(-1),
    }


def bound(sign, edge):
    if sign.shape != (2, 2, 7, 8, 2, 48, 4, 2, 16) or edge.shape != (48, 4, 2, 16):
        raise ValueError("Wrong sign/edge layout")
    # model, seed, condition, population, reader, wording, ticket, trajectory
    out = (
        sign[:, :, 1:6, :, 0, :, :2]
        .transpose(0, 1, 5, 6, 2, 3, 4, 7)
        .reshape(2, 2, 2, 2, 5, N)
    )
    e = np.broadcast_to(
        edge[:, :2].transpose(1, 2, 0, 3)[:, :, None], (2, 2, 8, 48, 16)
    ).reshape(2, 2, 1, N)
    return limit(out[..., 0:1, :], out[..., 1:, :], e)


def report():
    edge = old.targets(io.load(old.data.DEST, PINS[6672]))[0]
    rows = [
        bound(io.load(data.file(n, "freeze"), PINS[n])["sign"], edge)
        for data, n in ((previous, 6741), (new, 6779))
    ]
    return {
        "run": 6788,
        "registration": REG,
        "sources": [PINS[k] for k in (6596, 6598, 6672, 6741, 6779)],
        "direct": DIRECT,
        "cases": N,
        "target": TARGET,
        "layout": "Panel, model, seed, condition, group, direct reader. Upper allows a different oracle gate per case and opponent. Needed counts the fewest optimistic changes against that fixed opponent. N+1 means impossible, revised uses unlimited changes. Disagree counts the fraction of distinct actions when enabled.",
    }, {k: np.stack([x[k] for x in rows]) for k in rows[0]}


if __name__ == "__main__":
    io.save(DEST, *report())
