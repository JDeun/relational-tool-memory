"""R2186–2187. Apply fixed half-lives to the effect of delayed observations."""

import numpy as np
import rtm_carry_online_current_anchor_delayed as anchor
import torch

model = anchor.model
review = anchor.trial.score.review
PATH = anchor.PATH.with_name("rtm-autoresearch-2187-decay.npz")
LOCK = "191e13f8a9c872f3a6859cf48cc88ce925152c2db6ab7a36458a2ee0ed7a19de"
POLICIES = ("internal", "relationOff")
MODES = ("persistent", "all", "confirmed", "corrected")


def interpolate(base, p, start, choices, flips):
    lag = np.arange(64) - start[..., None] - 2
    wrong = ((flips >> choices.clip(min=0)) & 1).astype(bool) & (choices >= 0)
    assert not np.any((lag < 0) & (p != base))
    attenuated = base + np.exp2(-np.maximum(lag, 0) / 8) * (p - base)
    attenuated = np.where(lag <= 0, p, attenuated)
    return (
        np.stack(
            [
                p,
                attenuated,
                np.where(wrong[..., None], p, attenuated),
                np.where(wrong[..., None], attenuated, p),
            ],
            axis=1,
        ),
        lag,
        wrong,
    )


def prepare():
    assert (
        model.sha(anchor.PATH) == LOCK
        and model.sha(anchor.old.PATH) == anchor.REFERENCE
    )
    ix = [anchor.NAMES.index(k) for k in POLICIES]
    with np.load(anchor.PATH) as f, np.load(anchor.old.PATH) as g:
        assert (
            tuple(f["names"]) == anchor.NAMES and tuple(g["names"]) == anchor.old.NAMES
        )
        for k in ("steps", "flips"):
            np.testing.assert_array_equal(f[k], g[k])
        base = g["forecast"][anchor.old.NAMES.index("none")]
        p = f["forecast"][ix]
        q, lag, wrong = interpolate(
            base, p, f["start"][ix], f["choices"][ix], f["flips"]
        )
        assert (
            q.shape == (2, 4, 384, 9, 64) and -1e-12 <= q.min() <= q.max() <= 1 + 1e-12
        )
        for pred in q.reshape(-1, 384, 9, 64):
            assert (
                anchor.trial.inputs.twin.prior.prefix.audit(
                    pred, f["steps"], f["flips"]
                )[1]
                < 1e-10
            )
        return {
            "source": np.array(LOCK),
            "prior": np.array(anchor.REFERENCE),
            "modes": np.array(MODES),
            "policies": np.array(POLICIES),
            "base": base,
            "forecast": q,
            "lag": lag,
            "wrong": wrong,
        }


if __name__ == "__main__":
    torch.set_num_threads(1)
    model.save(PATH, prepare())
