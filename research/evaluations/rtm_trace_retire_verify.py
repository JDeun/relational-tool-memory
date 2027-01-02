"""R6052. Reconstruct choices, late recovery and gates without using stored summaries."""

import numpy as np
import rtm_identifier_verify as replay
import rtm_trace_audit as audit
import rtm_trace_retire_regret as regret

score = regret.score
plan = score.plan
feed = score.feed


def independent(v, z):
    h = np.isin(z["high"], [1, 2]).sum(-1)
    c = v["choice"]
    np.testing.assert_array_equal(
        c, v["prob"] * sum(0.7 * (1 - 0.3**t) for t in range(8)) + 0.65 < 2.4
    )
    np.testing.assert_array_equal(v["revision"][:, 0], v["revision"][:, 2])
    np.testing.assert_allclose(
        c[..., 16:].sum((-2, -1)) / (256 * 8), z["tail"], atol=1e-12, rtol=0
    )
    for i in range(2):
        diff = z["pair"][i, 14] - z["pair"][i, 0]
        stdev = np.linalg.norm(diff[3] - diff[3].mean()) / np.sqrt(256 * 255)
        stop = (c[i, 14, 3, :, 16:].sum() - c[i, 0, 3, :, 16:].sum()) / 2048
        resume = (c[i, 0, 4, :, 16:].sum() - c[i, 0, 3, :, 16:].sum()) / 2048
        pass_loss = (
            diff[3].mean() >= 0.005
            and diff[3].mean() > 2 * stdev
            and stop >= 0.2
            and resume >= 0.2
            and np.delete(diff.mean(1), 3).min() >= -0.005 - 1e-12
            and np.all(z["rates"][i, 0, :, 2] <= z["rates"][i, 14, :, 2] + 1e-12)
        )
        if pass_loss != z["improved"][i]:
            raise ValueError("Adoption gate mismatch")
        for name, ctrl in (
            ("relation", (7, 8, 9)),
            ("unique", (1, 2, 3, 4, 5, 6, 7, 8, 9, 12)),
        ):
            ok = True
            for j in ctrl:
                alt = z["pair"][i, j] - z["pair"][i, 0]
                se = np.linalg.norm(alt[0] - alt[0].mean()) / np.sqrt(256 * 255)
                ok = ok and (
                    alt[0].mean() >= 0.005
                    and alt[0].mean() > 2 * se
                    and alt[1:].mean(-1).min() >= -0.005 - 1e-12
                    and np.all(z["rates"][i, 0, :, 2] <= z["rates"][i, j, :, 2] + 1e-12)
                )
            if ok != z[name][i]:
                raise ValueError("Transfer gate mismatch")
    # No high-cost check is free in these streams.
    if not np.all(h >= 80):
        raise ValueError("Unexpected slack")
    end = c[:, :, 4, :, 16:]
    late = np.where(end, z["reject"][4, :, 16:, 1] + 0.65, z["reject"][4, :, 16:, 0])
    np.testing.assert_allclose(late.mean((-1, -2)), z["lateCost"], atol=1e-12, rtol=0)
    for j, strong in enumerate((True, False)):
        mask = (z["error"][4, :, 16:] < 0.2) == strong
        np.testing.assert_allclose(
            end[:, :, mask].mean(-1), z["freq"][:, :, j], atol=1e-12, rtol=0
        )


def main():
    for n, module in ((6046, feed), (6049, plan), (6050, score), (6051, regret)):
        replay.compare(module.DEST, score.PINS[n], module.report()[1])
    x = score.io.load(feed.DEST, score.PINS[6046])
    v = score.io.load(plan.DEST, score.PINS[6049])
    z = score.io.load(score.DEST, score.PINS[6050])
    independent(v, z)
    k = np.tile(z["keys"], (5, 1, 1))
    c = z["counts"].reshape(-1, 24, 2)
    memory = x["query"][np.argsort(feed.order())].reshape(len(c), 24, -1)
    a = audit.check_features(k, c, memory, feed.prior.encode)
    b = audit.check_features(
        k,
        c,
        np.moveaxis(v["prob"][0, 12:14], 0, -1).reshape(len(c), 24, 2),
        plan.filt.predict,
    )
    gap = audit.verify(z["state"], z["high"], v["choice"], z["pair"], z["rates"])
    print("Memory, filter and cost gaps", a, b, gap, "paired cells", z["pair"].size)


if __name__ == "__main__":
    main()
