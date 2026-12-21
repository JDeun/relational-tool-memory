"""R7199. Estimate false changes, remaining label error and downstream utility."""

import numpy as np
import rtm_repair_guardedit_policy as p
from rtm_repair_stopaudit_score import integrate

src, io, PINS = p.src, p.io, p.PINS
DEST = p.file(7199, "score")
LOCK = "44f0feeadc6f4332ddb2fef160f93949f097ea651412adedafda8a63758e7581"
COMMIT = "fde26f71ed304e9ecaac9bcabe82025090004bd1"


def compare(mean, wrong, passed):
    if (
        mean.shape != (5, 5, 2, 3, 68)
        or wrong.shape != (5, 5, 3)
        or passed.shape != (2,)
        or passed.dtype.kind != "b"
        or any(not ((x >= -p.EPS) & (x <= 1 + p.EPS)).all() for x in (mean, wrong))
    ):
        raise ValueError("Expected complete expected accuracy and risks")
    performance = mean[:2].mean(1)
    risk = wrong[:2].mean(1)
    guard = (risk[1, 2] <= risk[1, 0] * 0.5 + p.EPS) & (
        risk[0, 2] <= risk[0, 0] + 0.005 + p.EPS
    )
    active = performance[:, :, 2]
    best = active[0][:, src.panel.DIRECT].max(-1)
    change = active - performance[:, :, 0]
    gaps = np.stack(
        [
            np.stack((change[0, :, j], change[1, :, j], active[0, :, j] - best), -1)
            for j in (0, 46)
        ],
        axis=1,
    )
    adopt = (
        (gaps >= np.array([-0.005, 0.01, 0.01]) - p.EPS).all(-1)
        & passed[:, None]
        & guard
    )
    return {
        "gaps": gaps,
        "safer": np.asarray(guard),
        "accepted": adopt,
        "both": adopt.all(0),
    }


def report():
    if PINS[7198] != LOCK:
        raise ValueError("Guard actions changed")
    state = io.load(p.DEST, LOCK)["state"]
    bank = io.load(src.DEST, PINS[7192])["bank"]
    index = io.load(src.panel.src.DEST, PINS[7186])["index"]
    mass = io.load(p.old.cal.file(7160, "score"), PINS[7160])["mass"][1]
    prior = io.load(src.file(7193, "score"), PINS[7193])
    passed = io.load(src.file(7194, "verify"), PINS[7194])["passed"]
    result = integrate(np.full_like(state, 2), state, bank, mass, index)
    del result["usage"]
    if not np.allclose(
        result["wrong"][..., 0], prior["wrong"][..., 6], atol=p.EPS, rtol=0
    ) or not np.allclose(
        result["mean"][..., 0, :], prior["mean"][..., 6, :], atol=p.EPS, rtol=0
    ):
        raise ValueError("Ungated control changed")
    result.update(compare(result["mean"], result["wrong"], passed))
    return {
        "run": 7199,
        "registration": p.REG,
        "sources": [PINS[n] for n in (7160, 7186, 7192, 7193, 7194, 7198)],
        "freeze": LOCK,
        "commit": COMMIT,
        "readers": src.READERS,
        "floors": p.FLOOR.tolist(),
        "layout": "Trusted inspection with stability gates. Gaps per model and candidate for the .90 floor against ungated accuracy with mixed and clean histories, then the matched best direct method with mixed histories.",
    }, result


if __name__ == "__main__":
    io.save(DEST, *report())
