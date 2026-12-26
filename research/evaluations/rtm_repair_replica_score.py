"""R6596. Apply the registered replication criteria to five fresh scenarios."""

import numpy as np
import rtm_repair_replica_policy as policy
import rtm_repair_tied_score as old

data = policy.data
PINS = data.PINS
io = data.io
stream = policy.stream
DEST = data.file(6596, "score")
FREEZE = "370b6ea7e94cd972ea2ec63c8e03951941d52025"
CORE = (2, 4)
ROUTE = old.ROUTE


def measure(choices, edge):
    return (
        0.61375
        + 0.21375 * np.einsum("...cgpt,cgpt->...cgp", choices, edge) / stream.LENGTH
    )


def report():
    a = io.load(data.DEST, PINS[6587])
    z = io.load(stream.DEST, PINS[6590])
    u = io.load(policy.DEST, PINS[6595])
    dist = io.load(stream.mass.DEST, PINS[6441])
    topic, language, pairs = old.keys(a, data)
    coeff = np.stack(
        [
            old.edge(dist, h, topic[q])
            for h, q in zip(z["clean"], z["ticket"], strict=True)
        ]
    )
    path = measure(u["choice"], coeff)
    auto = measure(u["auto"], coeff)
    rate = path.mean(-1)
    sizes = []
    for j, name in enumerate(policy.MODELS):
        v = io.load(data.file(6592 + j, "apply-" + name), PINS[6592 + j])
        sizes.append([[x.size for x in v[label + "_matrix"]] for label in policy.ARMS])
    counts = np.array(sizes)
    savings = 1 - counts[:, 1:] / counts[:, :1]
    checks = old.tests(rate[..., :5, :], savings[:, 1], main=policy.MAIN)
    contrast = old.tests(rate[..., :5, :], savings[:, 0], main=1)
    np.testing.assert_array_equal(auto[:, :, 4], path[:, :, policy.MAIN, 0])
    np.testing.assert_array_equal(auto[:, :, 5], path[:, :, policy.MAIN, 1])
    return {
        "run": 6596,
        "registration": data.REG,
        "freeze": FREEZE,
        "arms": policy.ARMS,
        "heads": policy.HEADS,
        "scenarios": stream.SCENARIOS,
        "sources": [PINS[n] for n in (6441, 6587, 6590, 6592, 6593, 6595)],
        "layout": "R6571 criteria on the first five conditions. ProductSoft is primary. Product is a prespecified comparator only. Path, auto, rate and edge also include the two substitution conditions. Auto uses the R6594 classification on priority requests.",
    }, {
        "topic": topic,
        "language": language,
        "pairs": pairs,
        "edge": coeff,
        "path": path,
        "rate": rate,
        "auto": auto,
        "counts": counts,
        **checks,
        **{
            "product_" + k: contrast[k] for k in ("compact", "improve", "delta", "gate")
        },
    }


if __name__ == "__main__":
    io.save(DEST, *report())
