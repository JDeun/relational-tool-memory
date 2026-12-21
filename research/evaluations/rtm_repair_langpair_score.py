"""R7022. Pair all four language combinations by underlying request."""

import numpy as np
import rtm_repair_langpair_policy as policy
import rtm_repair_roletrust_score as dev

src = policy.src
io, PINS = src.io, src.PINS
LOCK = "649c364a2d25fd8a829632a307862c23f3818aa5b46c82a0f1b7a69464cbb6a4"
COMMIT = "42113b881ad24604052502d57816c39518fd8df8"
DEST = src.file(7022, "score")


def cross(primary, lang):
    """Put actual request and description languages first, retaining ticket order."""
    if primary.shape != (4, 2, 21, 64) or lang.shape != (4, 64):
        raise ValueError("Expected four matched panels")
    if not np.isin(lang, (0, 1)).all() or not np.array_equal(
        lang, lang[0] ^ (np.arange(4)[:, None] % 2)
    ):
        raise ValueError("Unexpected request labels")
    output = np.empty((2, 2, 2, 21, 64))
    for q, d in np.ndindex(2, 2):
        output[q, d] = np.where(lang[0] == q, primary[2 * d], primary[2 * d + 1])
    return output


def margins(paired, keep):
    mean = paired[..., keep].mean(-1)
    same = mean[np.arange(2), np.arange(2)]
    mixed = mean[np.arange(2), 1 - np.arange(2)]
    gain = same[:, :, 7] - mixed[:, :, 7]
    lex = gain - (same[:, :, 8] - mixed[:, :, 8])
    gap = same[:, :, 7] - same[:, :, dev.policy.DIRECT].max(2)
    return np.stack([gain, lex, gap])


def analyze(paired, pair, passed):
    if (
        pair.shape != (64, 2)
        or (pair[:, 0] == pair[:, 1]).any()
        or not np.isin(pair, np.arange(8)).all()
    ):
        raise ValueError("Invalid candidate pair")
    gain, lex, gap = margins(paired, np.ones(64, bool))
    leave = np.stack([margins(paired, (pair != j).all(1)) for j in range(8)])
    restored = passed.all(0)
    improved = restored & (gain >= 0.005 - 1e-12) & (leave[:, 0].min(0) > 1e-12)
    unique = restored & (gap >= 0.01 - 1e-12) & (leave[:, 2].min(0) > 1e-12)
    return {
        "matchGain": gain,
        "lexInteraction": lex,
        "matchGap": gap,
        "matchLeave": leave,
        "matchImproved": improved,
        "matchUnique": unique,
    }


def report():
    if PINS[7021] != LOCK:
        raise ValueError("Language predictions changed")
    data = io.load(src.DEST, PINS[7018])
    p = io.load(policy.DEST, LOCK)
    panels = [
        dev.evaluate(data, {key: x[j] for key, x in p.items()}, src.keys(j))
        for j in range(4)
    ]
    old = io.load(src.previous.file(7016, "score"), PINS[7016])
    for key, x in old.items():
        np.testing.assert_allclose(panels[0][key], x, rtol=0, atol=1e-12)
    out = policy.stack(panels)
    index = dev.policy.prior.C.tolist().index(0.30)
    out["paired"] = cross(out["rate"][:, index, 0], out["lang"])
    out.update(analyze(out["paired"], data["pair"], p["passed"]))
    info = dev.metadata(7022, src.REG, (7016, 7018, 7021), LOCK, COMMIT)
    info.update(
        panels=src.PANELS,
        layout="R7016 by panel first. Paired rates at c=.30 by request language then description language (English 0, Korean 1), model, reader, ticket. Match fields compare aligned to mismatched descriptions by request language and model. MatchLeave indexes removed tool then gain, lexical interaction, gap to best no-write, then language and model.",
    )
    return info, out


if __name__ == "__main__":
    io.save(DEST, *report())
