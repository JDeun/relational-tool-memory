"""R7802. Correct or keep when both sources of evidence may be wrong."""

import numpy as np
import rtm_repair_memointentnoise_policy as p
from rtm_repair_memointentcheck_score import anchor, slopes
from rtm_repair_memoretrust_score import adjusted

io, PINS = p.io, p.PINS
LOCK = "a43248101b92a15ffeee2131793aa7264611e211d6050d2ff3bca442d54b973f"
COMMIT = "8a09cf0c2d22d1c2b897dd09f855a53eb126df71"
DEST = p.file(7802, "score")


def score(ref, d, m, prior, z):
    accept = z["accept"]
    if accept.shape != (2, 64, 2, 2, 3, 2, 5, 6) or accept.dtype != bool:
        raise ValueError("Missing decisions")
    np.testing.assert_array_equal(z["quality"], p.QUALITY)
    a, b, c = (x[:, :, :, None, None, None, None, :] for x in slopes(ref, d))
    # Axes through this stage: model, item, language, query L, query R,
    # router, drift, reliability and decision rule.
    choose = (prior["order"][..., :3, None, None, None] + 1) / 2
    route = m["vote"][..., :3] * np.array([1, -1])[:, None]
    past = route[..., None, None, None] * np.array([1.0, 0.5])[:, None, None]
    checked = np.where(accept, (p.QUALITY / 10 - 1)[:, None], past)

    def combine(x, y):
        return (
            choose * x[:, :, :, :, None] + (1 - choose) * y[:, p.old.NEXT, :, None, :]
        )

    def reduce(x):
        return x.mean((3, 4)).transpose(0, 1, 2, 4, 5, 3, 6)[..., None]

    l = reduce(
        choose * checked[:, :, :, :, None] + (1 - choose) * past[:, :, :, :, None]
    )
    r = reduce(
        choose * past[:, p.old.NEXT, :, None, :]
        + (1 - choose) * checked[:, p.old.NEXT, :, None, :]
    )
    # A rejected check leaves both old decisions in place. Accepted
    # observations are independent of the status of the other tool.
    product = reduce(
        choose * checked[:, :, :, :, None] * past[:, p.old.NEXT, :, None, :]
        + (1 - choose) * past[:, :, :, :, None] * checked[:, p.old.NEXT, :, None, :]
    )
    adopted = reduce(combine(accept, accept))
    metrics = np.stack(
        np.broadcast_arrays(
            0.5 + (l + r) / 4,
            (1 + l + r + product) / 4,
            0.5 + (a * l + b * r) / 4,
            0.5 + c * product / 2,
            adopted,
        ),
        -1,
    )
    return metrics.reshape(2, 16, 4, 2, 2, 5, 3, 6, 2, 5).mean((2, 3))


def evaluate(ref, d, m, prior, z):
    groups = score(ref, d, m, prior, z)
    overall = groups.mean(1)
    summary = overall.mean((1, 2))
    np.testing.assert_array_equal(groups[:, :, :, :, :, 1, :, 4], 1)
    np.testing.assert_array_equal(groups[:, :, :, :, :, 2, :, 4], 0)
    np.testing.assert_array_equal(groups[:, :, 0, :, :, 0], groups[:, :, 0, :, :, 3])
    mean = groups.mean((2, 3))
    gain = mean[:, :, 0, 0, 0] - mean[:, :, 0, 1, 0]
    direct = mean[:, :, :1, 0, 0, 2:4] - mean[:, :, 1:3, 0, 1, 2:4]
    a = adjusted(gain[..., [0, 2]])
    b = adjusted(direct.reshape(2, 16, 4)).reshape(2, 2, 2)
    delta = gain.mean(1)
    keep = (
        (a <= 0.05).all(1)
        & (delta[:, 0] >= 0.01)
        & (delta[:, 2] >= 0.005)
        & (delta[:, 3] >= -0.005)
    )
    superior = keep & (b <= 0.05).all((1, 2)) & (direct.mean(1) >= 0.01).all((1, 2))
    return {
        "groups": groups,
        "overall": overall,
        "summary": summary,
        "gain": delta,
        "adjusted": a,
        "againstDirect": b,
        "keep": keep,
        "superior": superior,
    }


def report():
    if PINS[7801] != LOCK:
        raise ValueError("Acceptance policy changed")
    files = [
        p.old.base.file(7774, "policy"),
        anchor.file(7780, "policy"),
        p.old.mix.DEST,
        p.old.DEST,
        p.DEST,
    ]
    keys = [7774, 7780, 7792, 7795, 7801]
    return {
        "run": 7802,
        "registration": p.REG,
        "sources": [PINS[k] for k in keys],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Model, family, drift, reliability, router, policy, reader, metric (mean version, both versions, individual, joint, adoption). Summary weights the ten simulated environments equally.",
    }, evaluate(*(io.load(f, PINS[n]) for f, n in zip(files, keys, strict=True)))


if __name__ == "__main__":
    io.save(DEST, *report())
