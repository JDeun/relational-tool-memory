"""R2161. Attribute the advantage of error-based review to post-arrival outcomes."""

import json
import sys

import numpy as np
import rtm_carry_online_current_conditional_score as prior
import torch

trial = prior.trial
review = prior.review
REFERENCE = trial.PATH.with_name("rtm-autoresearch-2160-conditional.json")
RESULT = "8018ccd826e61efda16c1be25f0615e051f5fb83b08c9b72c6d04cf0c68a3f65"


def split(delta, choices, start, flips):
    """Separate evidence by observed reply. Use the entire population denominator."""
    t = np.arange(64)
    active = (choices >= 0)[..., None] & (t >= start[..., None] + 2)
    wrong = ((flips >> choices.clip(min=0)) & 1).astype(bool)[..., None]
    assert not delta[~active].any()
    charge = -review.PRICE * (t == start[..., None])
    pieces = {}
    for name, rows in (("clean", flips == 0), ("corrupt", flips != 0)):
        for key, part in (
            ("confirmed", delta * ~wrong),
            ("corrected", delta * wrong),
            ("cost", charge),
        ):
            pieces[name + "_" + key] = np.einsum(
                "hpt,p->ht", part * rows[..., None], review.select.WEIGHT
            )
    assert not pieces["clean_corrected"].any()
    pieces["corrected"] = pieces["corrupt_corrected"]
    for key in ("confirmed", "cost"):
        pieces[key] = pieces["clean_" + key] + pieces["corrupt_" + key]
    for key in ("clean", "corrupt"):
        pieces[key] = sum(
            pieces[key + "_" + sub] for sub in ("corrected", "confirmed", "cost")
        )
    pieces["brier"] = pieces["confirmed"] + pieces["corrected"]
    pieces["net"] = pieces["brier"] + pieces["cost"]
    np.testing.assert_allclose(
        pieces["clean"] + pieces["corrupt"], pieces["net"], atol=1e-15, rtol=0
    )
    return pieces


def report(lock):
    assert trial.model.sha(trial.PATH) == lock and trial.model.sha(REFERENCE) == RESULT
    prev = json.loads(REFERENCE.read_text())
    assert prev["source"] == lock
    with np.load(trial.PATH) as f:
        assert tuple(f["names"]) == trial.NAMES
        q = f["forecast"]
        args = [f[k] for k in ("choices", "start", "flips")]
    y = review.previous.score.prior.prev.source.direct.load()[3].reshape(384, 1, 64)
    loss = (q - y) ** 2
    draws = review.paired.draws()
    mask = np.ones((3, 128, 64), bool)

    def stats(tab):
        return {
            k: review.paired.estimate(v.reshape(mask.shape), draws, mask)
            for k, v in tab.items()
        }

    parts = {}
    for name in ("internal", "error"):
        i = trial.NAMES.index(name)
        parts[name] = split(
            loss[trial.NAMES.index("none")] - loss[i], args[0][i], args[1][i], args[2]
        )
    gap = {k: parts["error"][k] - v for k, v in parts["internal"].items()}
    gap["aboveHalf"] = gap["corrected"] - 0.5 * gap["brier"]
    for key, field in (("brier", "all"), ("net", "net")):
        np.testing.assert_allclose(
            gap[key].mean(),
            -prev["primary"]["error"][field]["mean"],
            atol=1e-15,
            rtol=0,
        )
    assert gap["brier"].mean() > 0
    return {
        "run": 2161,
        "source": lock,
        "reference": RESULT,
        "draws": len(draws),
        "policies": {k: stats(v) for k, v in parts.items()},
        "gap": stats(gap),
        "share": float(gap["corrected"].mean() / gap["brier"].mean()),
        "prediction": bool(gap["aboveHalf"].mean() >= 0),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
