"""R5968. Verify the release study using all actual actions and independent weights."""

import numpy as np
import rtm_dispatch_outcome as task
import rtm_dispatch_verify as counter
import rtm_identifier_verify as replay

d = task.d


def check(v, r, controls=task.CONTROLS):
    index = np.argsort(d.feed.shuffle())[56:]
    choice = np.take(v["decisions"], index, axis=3)
    np.testing.assert_array_equal(choice, r["choice"])
    # Every intervention, including the ones the policy did not select.
    bits, outputs = counter.counterfactuals()
    probe, zero, one = np.moveaxis(choice, -1, 0)
    family = np.arange(4)[None, None, None, None, :, None]
    state = np.arange(4)
    n = np.repeat(np.arange(24), 2)[None, None, None, :, None, None]
    branch = bits[family, probe[..., None], state]
    action = np.where(branch, one[..., None], zero[..., None])
    status = outputs[family, state, action, n]
    for k, a in (("bit", branch), ("action", action), ("status", status)):
        np.testing.assert_array_equal(a, r[k])
    # Represent each history as proportions with denominator 1400.
    part = np.zeros_like(r["pair"])
    charge = np.array([0, 100, 200, 65])[status] + 6 * (probe[..., None] != 0)
    for world in range(3):
        for h, hits in enumerate([0, 2, 4, 6]):
            correct = [2 * hits + 1, 13 - 2 * hits, 7][world]
            for label in (0, 1):
                ba = 70 * (correct if label == 0 else 14 - correct)
                weight = np.array([238, 980 - ba, ba, 182])
                x = charge[:, :, h, label::2]
                part[:, :, world] += (x @ weight).sum(-1) / (1400 * 100 * 4 * 4 * 2)
    err = float(np.max(abs(part - r["pair"])))
    if err > 1e-12:
        raise ValueError("Independent pair costs disagree")
    np.testing.assert_allclose(part.mean(-1), r["cost"], atol=1e-12, rtol=0)
    np.testing.assert_allclose(r["rates"].sum(-1), 1, rtol=0, atol=1e-12)
    expenses = r["rates"] @ np.array([0, 1, 2, 0.65]) + 0.06 * (
        1 - r["probeRate"][:, :, 0, None]
    )
    np.testing.assert_allclose(expenses, r["cost"], atol=1e-12, rtol=0)
    for i in (0, 1):
        passes = True
        for m in controls:
            diff = part[i, m] - part[i, 0]
            se = np.sqrt(((diff[0] - diff[0].mean()) ** 2).sum() / (23 * 24))
            passes = (
                passes
                and diff[0].mean() >= 0.005
                and diff[0].mean() > 2 * se
                and r["rates"][i, m, 0, 2] + 1e-12 >= r["rates"][i, 0, 0, 2]
                and np.all(diff[1:].mean(-1) >= -0.005 - 1e-12)
            )
        if bool(passes) != r["keep"][i]:
            raise ValueError("Decision mismatch")
    return err


def main():
    for n, mod in ((5966, d), (5967, task)):
        replay.compare(mod.DEST, d.PINS[n], mod.report()[1])
    v = d.io.load(d.DEST, d.PINS[5966])
    r = d.io.load(task.DEST, d.PINS[5967])
    error = check(v, r)
    print(
        "Verified",
        r["status"].size,
        "actual outcomes,",
        r["pair"].size,
        "paired costs, max error",
        error,
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    main()
