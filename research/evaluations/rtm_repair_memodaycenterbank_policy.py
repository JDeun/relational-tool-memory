"""R9034. Independently reconstruct both direct controls from the stored hidden states."""

import numpy as np
import rtm_repair_memodaycenterbank_data as data


def validate(raw, ep, head):
    eq = np.testing.assert_array_equal
    for key in ("address", "order"):
        eq(raw[key], ep[key])
    a = ep["address"]
    eq(a[0], np.arange(64))
    eq(a[0], a[2])
    eq(np.sort(a[1]), a[0])
    wrong = a[1] != a[0]
    eq(a[1, wrong], a[0, wrong] ^ 16)
    eq(wrong[::2], wrong[1::2])
    eq(wrong.reshape(2, 32).sum(-1), [16, 16])
    z = raw["states"].astype(np.float64)
    c = raw["pairs"].astype(np.float64).mean(1)
    mean = c.reshape(32, 2, -1).mean(0)
    lang = np.arange(64) % 2
    centered = z - mean[lang, None]
    v = c[a] - mean[lang]
    sim = (v[:, :, None] * centered).sum(-1) / (
        np.maximum(1e-8, np.linalg.norm(v, axis=-1))[..., None]
        * np.maximum(1e-8, np.linalg.norm(centered, axis=-1))
    )
    refs = raw["refs"][a]
    proj = -0.5 * (v * (head["coef"].astype(float) / head["scale"])[lang]).sum(-1)
    mean_delta = -0.5 * refs.astype(float).mean(-1)
    for key, x in (
        ("sim", sim),
        ("projected", proj[..., None]),
        ("late", mean_delta[..., None]),
    ):
        np.testing.assert_allclose(
            raw[key], np.broadcast_to(x, (3, 64, 4)), atol=2e-5, rtol=1e-5
        )
        eq(raw[key][0], raw[key][2])
    gate = (sim >= 0.15) & (refs[..., 0] > refs[..., 1])[..., None]
    eq(raw["gate"], gate)
    rawscore = raw["scores"].astype(float)
    eq(rawscore[0], rawscore[2])
    base, inner, always = rawscore.transpose(1, 0, 2, 3)
    eq(base[0], base[1])
    eq(inner, np.where(gate, always, base))
    eq(rawscore[0][:, ~wrong], rawscore[1][:, ~wrong])
    late = raw["late"].astype(float)
    score = np.stack(
        [
            base,
            inner,
            base + gate * late,
            base + gate * raw["projected"],
            always,
            base + late,
        ],
        axis=1,
    )
    eq(score[0], score[2])
    g = raw["general"]
    if (
        g.shape != (24, 4)
        or np.any(g[:, 0])
        or np.any(g[:, 1] < 0)
        or not np.isfinite(g).all()
    ):
        raise ValueError("Unexpected general probe drift")
    if not (raw["latency"] > 0).all():
        raise ValueError("Missing measured batch")
    changes = np.sum(g[:, 2] != g[:, 3])
    return {
        "pred": (score > 0).astype(np.int64),
        "scores": score,
        "wrong": wrong,
        "accepted": np.array(
            [[gate[k, ~wrong].sum(), gate[k, wrong].sum()] for k in range(3)]
        ),
        "simOnly": np.array([np.sum(sim[1, mask] >= 0.15) for mask in (~wrong, wrong)]),
        "changedScores": (score != score[:1]).sum((2, 3)),
        "generalMean": g[:, 1].mean(),
        "topChanges": changes,
        "preserved": np.asarray(g[:, 1].mean() <= 0.02 and changes <= 1),
        "seconds": raw["latency"].sum(-1) / 1000,
        "p95": np.quantile(raw["latency"], 0.95, axis=-1),
    }


def report():
    return {
        "run": 9034,
        "registration": data.REG,
        "arms": data.ARMS,
        "sources": [data.PINS[n] for n in range(9031, 9034)],
        "layout": "Gates and scores reconstructed before labels. Accepted counts split by unchanged and exchange-designated slots. Three actually measured branches by phase. Score restoration exact.",
    }, validate(data.read(9033), data.read(9032), data.read(9031))


if __name__ == "__main__":
    data.io.save(data.file(9034, "policy"), *report())
