"""Read-only checks for the two post-scoring comparisons in verification-timing.md."""

import numpy as np
import rtm_repair_memogap_policy as gap
import rtm_repair_memopairgoal_policy as pair
import rtm_repair_memophase_policy as phase
import rtm_repair_memoselective_data as src
import rtm_repair_memosparse_policy as sparse
from rtm_repair_memopairgoal_score import decode


def load(module, n, stage):
    return src.io.load(module.file(n, stage), src.PINS[n])


def imitation(z):
    v = z["vote"]
    target = z["margins"][..., 0]
    prediction = z["margins"][..., 18]
    difference = (v[..., 0] != v[..., 18]).sum((1, 2))
    ties = (v[..., 0] == 0).sum((1, 2))
    total = target.var((1, 2))
    if (total <= 0).any():
        raise ValueError("Constant teacher")
    return difference, ties, 1 - ((target - prediction) ** 2).mean((1, 2)) / total


def post_change(votes, z):
    # Weight conditions equally, even when a late switch leaves fewer steps.
    per = []
    for t in (32, 25, 39):
        a = z["switch"] == t
        if a.sum() != 12:
            raise ValueError("Missing post-switch scenarios")
        per.append(
            decode(
                votes, z["truth"][a, :, t:], z["pick"][a, :, t:], z["reverse"][a, :, t:]
            )
        )
    return np.stack(per).reshape(3, 2, 6, 8, 2, 24).mean((0, 2))


def main():
    x = load(src, 7722, "policy")
    print("Mismatches, ties and test R-squared", *imitation(x))
    for module, n in ((pair, 7726), (phase, 7729), (gap, 7732), (sparse, 7735)):
        y = load(module, n, "score")
        np.testing.assert_array_equal(y["response"][..., 0], y["response"][..., 18])
        print(n, "same model answers after replay")
    scores = post_change(x["vote"], load(sparse, 7734, "policy"))
    np.testing.assert_array_equal(scores[..., 0], scores[..., 18])
    print(
        "Post-change scores by rate set, method and backbone for internal, numeric and external readouts"
    )
    print(scores[:, :2, :][:, :, :, [0, 11, 17]])


if __name__ == "__main__":
    main()
