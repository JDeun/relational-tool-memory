"""R7140. Verify the trained writes and every inspection on the new inputs."""

import numpy as np
import rtm_repair_freshgate_score as score
from rtm_repair_farbank_tools import execute
from rtm_repair_orientuse_check import _posterior, old
from rtm_repair_orientuse_verify import check
from rtm_repair_reliant_audit import _routes


def intermediates(data, policy, passed):
    slots, labels = _routes(data)
    bank = np.asarray(old._STATES)
    expected = bank[policy["state"]] * bank[:4, None, None, None, None, :]
    for key, value in (
        ("action", expected),
        ("conflict", old.previous._conflicts(data["gram"], labels)),
        ("passed", passed),
        ("noise", [0, 10, 20, 30, 50]),
        ("mix", p.old.old.old.MIX),
    ):
        if not np.array_equal(policy[key], value):
            raise ValueError(f"Inconsistent {key}")
    for k, v, b in np.ndindex(16, 2, 2):
        x = data["historyExample"][4 * k + v, 0]
        if execute(k // 2, b, x) != policy["historyReply"][k, v, b]:
            raise ValueError("Inconsistent history reply")
    for t, b in np.ndindex(128, 2):
        if (
            execute(slots[t] // 2, b, data["example"][t, 0])
            != policy["liveReply"][t, b]
        ):
            raise ValueError("Inconsistent live reply")
    post = np.empty((4, 2, 2, 16, 2))
    for w, v, b, k in np.ndindex(4, 2, 2, 16):
        # A routed reply agrees with the recorded first function when
        # the stored sign and effective side have the same orientation.
        reply = int(bank[w, v]) * (1 - 2 * b)
        pair = _posterior(policy["q"][w, k], reply)
        post[w, v, b, k] = pair[::-1] if v else pair
    if not np.allclose(post, policy["posterior"], rtol=0, atol=1e-12):
        raise ValueError("Inconsistent posterior")


p = score.p
io, PINS = p.io, p.PINS
DEST = p.file(7140, "verify")


def report():
    data = io.load(p.current.src.DEST, PINS[7132])
    fixed = io.load(p.current.DEST, PINS[7135])
    passed = io.load(p.current.src.file(7137, "verify"), PINS[7137])["passed"]
    policy = io.load(p.DEST, PINS[7138])
    result = io.load(score.DEST, PINS[7139])
    intermediates(data, policy, passed)
    return {
        "run": 7140,
        "registration": p.REG,
        "sources": [PINS[i] for i in (7132, 7135, 7137, 7126, 7138, 7139)],
        "layout": "Reconstruct the posterior and actions, permit at most one inspected input per eight tickets and compare all conditional and mixed results.",
    }, check(data, fixed, policy, result, passed, True)


if __name__ == "__main__":
    io.save(DEST, *report())
