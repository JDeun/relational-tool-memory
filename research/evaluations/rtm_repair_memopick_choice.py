"""R7840. Commit probe preferences before executing any held-out probe."""

import json
from pathlib import Path

import rtm_regex_alert as io
from rtm_repair_memocalcvalue_policy import valuation

CHOICES = io.ROOT / "memopick-before-probing.json"


def cases():
    import rtm_repair_memopick_first as a
    import rtm_repair_memopick_second as b

    return (*a.pairs(), *b.pairs())


def decide(observed, probes, question):
    def value(probe):
        v = valuation(observed, probe, question)
        return (v[0], v[2], v[3], v[4])

    u, v = map(value, probes)
    if u[1:3] != v[1:3]:
        raise ValueError("Changed hypotheses before observing a reply")
    which = int(u[0] > v[0]) - int(u[0] < v[0])
    return {
        "observed": observed,
        "probes": probes,
        "question": question,
        "value": [str(u[0]), str(v[0])],
        "votes": [*u[1:], v[-1]],
        "choice": which,
    }


def schedule(rows):
    saved = []
    for _, _, fn, h, u, v, q, _ in rows:
        # Candidate answers are given by the task; do not call either probe.
        choices = (repr(q), *(repr(f(*q)) for f in fn))
        saved.append(
            [decide((repr(h), repr(f(*h))), (repr(u), repr(v)), choices) for f in fn]
        )
    return saved


def ordering():
    return json.dumps(schedule(cases()), sort_keys=True, indent=1) + "\n"


def save(path: Path = CHOICES):
    data = ordering()
    with path.open("x") as out:
        out.write(data)
    print(path.name, io.sha(path))


if __name__ == "__main__":
    save()
