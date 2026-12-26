"""R7761. Cross-check the new results using both independent integer verifiers."""

import rtm_repair_memoallocation_verify as equal
import rtm_repair_memoallocshift_policy as p
import rtm_repair_memoriskvalue_verify as risk

io, PINS = p.io, p.PINS
DEST = p.file(7761, "verify")


def verify(d, first, second, test, z, y):
    a = equal.verify(d, test, z, y)
    b = risk.verify(
        first, second, test, z, {k[4:]: v for k, v in y.items() if k.startswith("risk")}
    )
    return dict(**a, **{"risk" + key: v for key, v in b.items()})


def report():
    sources = (7707, 7722, 7753, 7756, 7759, 7760)
    paths = (
        p.src.previous.previous.previous.file(7707, "policy"),
        p.src.previous.previous.file(7722, "policy"),
        p.src.DEST,
        p.src.file(7756, "policy"),
        p.DEST,
        p.file(7760, "score"),
    )
    inputs = [io.load(path, PINS[n]) for n, path in zip(sources, paths, strict=True)]
    return {
        "run": 7761,
        "registration": p.REG,
        "sources": [PINS[k] for k in sources],
        "layout": "R7748 and R7752 independent checks. Refitting conditional values for verification uses only R7707 and R7722.",
    }, verify(inputs[2], inputs[0], inputs[1], *inputs[3:])


if __name__ == "__main__":
    io.save(DEST, *report())
