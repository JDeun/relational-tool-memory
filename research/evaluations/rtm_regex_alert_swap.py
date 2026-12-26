"""R5800. Swap selected inspections and forecasts on the same alert histories."""

import numpy as np
import rtm_regex_alert as task
import rtm_regex_alert_score as s

REG = "c9e98d19aeb81f6f1dce06efac1d5dd8581e6c49"
SOURCE = "8adecc4eaddc4c5297347c27372be7635ca2a1a01873ae21a68292fb5abfb41e"
DEST = task.DEST.with_name("rtm-autoresearch-5800-regex-alert-swap.json")
ARMS = (0, 7)


def split(loss):
    # Negative values mean the internal method incurs extra cost vs direct.
    if loss.shape[-3:-1] != (2, 2):
        raise ValueError("Expected two policies and two predictors")
    hh, hd, dh, dd = (loss[..., i, j, :] for i, j in np.ndindex(2, 2))
    choice = ((dd - hd) + (dh - hh)) / 2
    forecast = ((dd - dh) + (hd - hh)) / 2
    np.testing.assert_allclose(choice + forecast, dd - hh, atol=1e-12, rtol=0)
    return np.stack([choice, forecast], axis=-2)


def evaluate(v, a):
    # Forced actions already contain the corresponding model's answer-specific
    # forecasts for the same native reply. Use the policy's selected action.
    f = v["forecast"]
    truth, law = v["truth"], v["law"]
    costs = np.empty((*a.shape[:2], 2, 2, len(law)))
    for i, j in np.ndindex(2, 2):
        chosen = a[:, :, i]
        available = f[:, :, ARMS[j], 1:4]
        picked = np.take_along_axis(
            available, chosen[:, :, None, :, None, None], axis=2
        ).squeeze(2)
        price = task.FEE * (chosen != 0)
        costs[:, :, i, j] = (
            np.einsum("...ic,ic->...i", ((picked - truth) ** 2).mean(-1), law) + price
        )
        if i == j:
            np.testing.assert_array_equal(picked, f[:, :, ARMS[i], 0])
            np.testing.assert_allclose(
                costs[:, :, i, j], v["loss"][:, :, ARMS[i], 0], atol=1e-12, rtol=0
            )
    diff = a[:, :, 0] != a[:, :, 1]
    phi = split(costs)
    np.testing.assert_array_equal(phi[:, :, 0][~diff], 0)
    return costs, phi, diff


def report():
    v = task.load(s.DEST, SOURCE)
    obs = task.load(s.probes.DEST, s.LOCK)
    a = np.take(obs["actions"], ARMS, axis=2)[..., np.argsort(v["order"])]
    loss, phi, diff = evaluate(v, a)
    rows = phi.mean(-1)
    novel = phi[..., v["mask"]].mean(-1)
    block = phi.reshape(*phi.shape[:-1], 4, -1)
    se = np.sqrt(block.var(-1, ddof=1).sum(-1) / block.shape[-1]) / 4
    return (
        {
            "run": 5800,
            "registration": REG,
            "source": SOURCE,
            "models": s.probes.NAMES,
            "effects": ["choice", "forecast"],
            "arms": ["hidden", "bayes"],
            "mean": rows.tolist(),
            "novel": novel.tolist(),
            "prediction": (rows.mean(1)[:, 1] < rows.mean(1)[:, 0]).tolist(),
            "axes": "loss=model,development sample,policy,predictor,history; contribution=model,sample,effect,history, positive for internal savings",
        },
        {
            "loss": loss,
            "contribution": phi,
            "se": se,
            "different": diff,
            "novel": v["mask"],
            "actions": a,
        },
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    task.save(DEST, *report())
