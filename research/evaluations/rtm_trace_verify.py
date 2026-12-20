"""R6045. Independently reconstruct both feedback paths, timing and adoption rules."""

import numpy as np
import rtm_identifier_verify as replay
import rtm_trace_audit as audit
import rtm_trace_score as score

plan = score.plan
feed = plan.feed
io = plan.io
PINS = plan.PINS


def decisions(v, z):
    # Verify decisions against a comparison of the two costs independently.
    np.testing.assert_array_equal(
        v["choice"], v["prob"] * (5.6 - 1 + 0.3**8) + 0.65 < 2.4
    )
    for i in (0, 1):
        for gate, ctrl in (
            ("relation", (7, 8, 9)),
            ("unique", (1, 2, 3, 4, 5, 6, 7, 8, 9)),
        ):
            passed = True
            for c in ctrl:
                diff = z["pair"][i, c] - z["pair"][i, 0]
                se = np.linalg.norm(diff[0] - diff[0].mean()) / np.sqrt(128 * 127)
                passed = passed and (
                    diff[0].mean() >= 0.005
                    and diff[0].mean() > 2 * se
                    and diff[1:].mean(-1).min() >= -0.005 - 1e-12
                    and np.all(z["rates"][i, 0, :, 2] <= z["rates"][i, c, :, 2] + 1e-12)
                )
            if passed != z[gate][i]:
                raise ValueError("Different gate")
        switched = np.count_nonzero(
            (v["revision"][i, 0] < plan.CUT) != (v["revision"][i, 1] < plan.CUT)
        )
        if switched != z["changed"][i]:
            raise ValueError("Mismatched correction decisions")


def main():
    for n, module in ((6039, feed.data), (6040, feed), (6043, plan), (6044, score)):
        replay.compare(module.DEST, PINS[n], module.report()[1])
    x = io.load(feed.DEST, PINS[6040])
    v = io.load(plan.DEST, PINS[6043])
    z = io.load(score.DEST, PINS[6044])
    keys = np.tile(z["keys"], (4, 1, 1))
    counts = z["counts"].reshape(512, 24, 2)
    payload = x["query"][np.argsort(feed.order())].reshape(512, 24, -1)
    a = audit.check_features(keys, counts, payload, feed.encode)
    direct = np.moveaxis(v["prob"][0, 5:8], 0, -1).reshape(512, 24, 3)
    b = audit.check_features(keys, counts, direct, plan.direct.predict)
    c = audit.verify(z["state"], z["high"], v["choice"], z["pair"], z["rates"])
    decisions(v, z)
    print("Feature and cost gaps", a, b, c, "paired cells", z["pair"].size)


if __name__ == "__main__":
    main()
