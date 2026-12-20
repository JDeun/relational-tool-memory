"""R5937. Check hashes, six-way marginals and costs by scalar enumeration."""

import numpy as np
import rtm_exemplar_score as score
import rtm_identifier_verify as replay

p = score.plan


def enumerate_cost(prob, y):
    # Sum all counterfactuals, consulting exactly one reply in each scenario.
    tool = np.zeros((2, 10, 3, 24))
    trust = np.zeros((2, 10, 24))
    for t, i in np.ndindex(24, 4):
        for f in (0, 1):
            same = f == int(not y[t, i])
            for k, q in enumerate((0.0, 0.25, 0.5)):
                weight = (1 - q if same else q) / 12
                for j, other in enumerate(h for h in range(4) if h != i):
                    b = y[t, other]
                    tool[:, :, k, t] += weight * (prob[:, :, k, t, i, f, j] - b) ** 2
                    if q == 0.25:
                        trust[:, :, t] += weight * (prob[:, :, 0, t, i, f, j] - b) ** 2
    tool[:, :-1] += 0.04 / 3
    trust[:, :-1] += 0.04 / 3
    return tool, trust


def check_beliefs(v):
    H = v["hypotheses"]
    np.testing.assert_array_equal(H.sum(-1), 2)
    assert len(np.unique(H, axis=0)) == 6
    for k, q in enumerate((0.0, 0.25)):
        for i, f in np.ndindex(4, 2):
            z = v["score"][:, :, :, i, f]
            w = np.exp(z - z.max(-1, keepdims=True))
            w *= np.where(H[:, i] == 1 - f, 1 - q, q)
            marg = (w @ H) / w.sum(-1, keepdims=True)
            expected = np.delete(marg, i, axis=-1)
            np.testing.assert_allclose(
                expected, v["prob"][:, :9, k, :, i, f], rtol=0, atol=1e-12
            )


def main():
    for n, module in ((5931, p.source), (5934, p), (5935, score.obs), (5936, score)):
        _, arrays = module.report()
        replay.compare(module.DEST, p.PINS[n], arrays)
    v = p.io.load(p.DEST, p.PINS[5934])
    check_beliefs(v)
    risk = p.io.load(score.DEST, p.PINS[5936])
    tool, trust = enumerate_cost(v["prob"], risk["truth"])
    for k, ref in (("tool", tool), ("trustTool", trust)):
        np.testing.assert_allclose(risk[k], ref, rtol=0, atol=1e-12)
    print(
        "Checked six sources, both role marginals and",
        tool.size + trust.size,
        "tool costs.",
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    main()
