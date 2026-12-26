"""R7790. Family-level inference for paired semantic selection and activation cost."""

import numpy as np
import rtm_repair_memointent_policy as p
from rtm_repair_memoretrust_score import adjusted

io, PINS, src = p.io, p.PINS, p.src
LOCK = "b28a0cd3d62388907b374223a3cff3a58fa6da52dcb0d748bd6767f50da7b8aa"
COMMIT = "5cacd3e965802f73dbe901aaaeb7c3ac71632a5d"
DEST = src.file(7790, "score")
# Flagged by a cross-reader review before scoring. Kept in every primary estimate.
UNCLEAR = (3, 16, 30, 39, 40, 46, 60)
DUPLICATE_THEME = (14, 48)


def evaluate(z, raw):
    v = z["vote"]
    if v.shape != (2, 64, 2, 2, 11) or not np.isin(v, [-1, 0, 1]).all():
        raise ValueError("Unexpected choices")
    single = p.sign(z["single"])
    if single.shape != (2, 64, 2, 2, 2, 3):
        raise ValueError("Missing single display")
    answer = np.array([1, -1])
    points = (1 + v * answer[:, None]) / 2
    np.testing.assert_array_equal(points[..., 10], 0.5)
    item = points.mean((2, 3))
    groups = item.reshape(2, 16, 4, 11).mean(2)
    overall = groups.mean(1)
    language = points.mean((1, 3))
    domain = groups.reshape(2, 2, 8, 11).mean(2)
    separate = ((1 + single * answer[:, None, None]) / 2).mean((1, 2, 3))
    disagreement = (single[..., 0, :] != single[..., 1, :]).mean((1, 2, 3))
    diff = groups[..., :1] - groups[..., 1:2]
    other = groups[..., :1] - groups[..., 2:9]
    a, b = adjusted(diff)[:, 0], adjusted(other)
    keep = (
        (overall[:, 0] >= 0.65)
        & (diff.mean(1)[:, 0] >= 0.02)
        & (language[:, :, 0] > language[:, :, 1]).all(1)
        & (domain[:, :, 0] - domain[:, :, 1] >= -0.01).all(1)
        & (a <= 0.05)
    )
    superior = keep & (other.mean(1) >= 0.02).all(1) & (b <= 0.05).all(1)
    general = np.stack([r["control"] for r in raw])
    if general.shape != (2, 24, 4) or not np.isfinite(general).all():
        raise ValueError("General controls required")
    kl = general[:, :, 1].mean(1)
    changed = (general[:, :, 2] != general[:, :, 3]).mean(1)
    preserved = (general[:, :, 0] == 0).all(1) & (kl <= 0.02) & (changed <= 0.05)
    filtered = np.delete(item, UNCLEAR, axis=1).mean(1)
    distinct = np.delete(item, UNCLEAR + DUPLICATE_THEME, axis=1).mean(1)
    return {
        "overall": overall,
        "groups": groups,
        "language": language,
        "domain": domain,
        "individual": item,
        "single": separate,
        "disagreement": disagreement,
        "adjusted": a,
        "againstDirect": b,
        "keep": keep,
        "superior": superior,
        "kl": kl,
        "changed": changed,
        "preserved": preserved,
        "filtered": filtered,
        "distinct": distinct,
    }


def report():
    if PINS[7789] != LOCK:
        raise ValueError("Changed votes")
    raw = [io.load(src.file(n, m), PINS[n]) for n, m in enumerate(src.MODELS, 7787)]
    return {
        "run": 7790,
        "registration": src.REG,
        "sources": [PINS[7787], PINS[7788], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Holm correction within two baseline and fourteen comparator tests. Separately check KL and top token on unrelated writes. Exploratory filtered and distinct rows omit seven wording concerns then two related themes.",
        "excluded": UNCLEAR,
        "related": DUPLICATE_THEME,
    }, evaluate(io.load(p.DEST, LOCK), raw)


if __name__ == "__main__":
    io.save(DEST, *report())
