"""R6440. Verify equality ticket by ticket and test selector label isolation."""

import numpy as np
import rtm_repair_factor_select as select

score = select.score
mix = select.mix
PINS = mix.PINS
io = mix.io
DEST = mix.file(6440, "verify")


def ticket_values(active, target, prior, observed):
    post = 0.61375 + 0.21375 * target * (active @ observed)
    vote = active @ (prior["prob"] * prior["orient"])
    sampled = 0.61375 + 0.21375 * target * vote * (observed @ prior["sign"])
    return post, sampled


def report():
    prior = io.load(mix.DEST, PINS[6437])
    model = io.load(score.DEST, PINS[6438])
    held = io.load(select.DEST, PINS[6439])
    y = io.load(score.priority.DEST, PINS[6434])
    fam = io.load(score.priority.data.DEST, PINS[6428])["family"]
    target = 1.0 - 2 * y["topic"]
    active, text = score.predictions()
    for m, s, j, f in np.ndindex(held["cuts"].shape):
        altered = target.copy()
        altered[fam == f] *= -1
        params, cut = select.fit(active[m, s, j], text[m, j], fam != f, altered, prior)
        np.testing.assert_array_equal(params, held["params"][m, s, j, f])
        if cut != held["cuts"][m, s, j, f]:
            raise ValueError("Excluded label affected selection")
    post, matched = ticket_values(active, target, prior, model["group"][0])
    np.testing.assert_allclose(post, matched, rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        post.mean(-1), y["avg"][:, :, 0, :, 0], rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        matched.mean(-1), model["random"][:, :, 0], rtol=0, atol=1e-12
    )
    controls = np.concatenate(
        [y["avg"][..., 1, None], model["random"][..., None], held["rate"]], axis=-1
    )
    margin = y["avg"][..., 0, None] - controls
    passed = margin >= np.array([0.03, 0.01, 0.01, 0.01, 0.01]) - 1e-12
    return {
        "run": 6440,
        "registration": mix.REG,
        "sources": [PINS[n] for n in (6418, 6428, 6433, 6434, 6437, 6438, 6439)],
        "controls": ("off", "random", *select.CONTROLS),
        "isolationChecks": held["cuts"].size,
        "layout": "Basic-mixture ticket score by model, seed, wording and ticket. Margins and gates use model, seed, group, wording and control.",
    }, {
        "post": post,
        "matched": matched,
        "margin": margin,
        "passed": passed,
        "adopt": passed.all((0, 1, 2, 4)),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
