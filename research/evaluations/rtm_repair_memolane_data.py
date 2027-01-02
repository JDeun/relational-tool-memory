"""R8023. Observed receipt preceding the request. Blank, text and slot share one prefix."""

import numpy as np
import rtm_prefix_locks as locks
import rtm_regex_alert as io
import rtm_repair_memolane_env as env

PINS = locks.PINS

REG = "acf235980f0ce5beb0bd17205971c5aaa60c412e"
MODELS = ("qwen", "gemma")
ARMS = ("blank", "text", "slot")


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memolane-{label}.json"


DEST = file(8023, "data")


def forced(transport, preferred):
    field = env.FIELDS[transport][1]
    return preferred + '"},"' + field + '":{"value":'


def prompt(transport, site, preferred, other, cap, request, historical):
    start = env.prefix(transport, site)
    left = (
        f"One lane is capped at {cap}. The other can accept {request}. The capped lane may change. 1 means accepted, 0 means rejected.\n"
        f"Old check: {preferred} for {request} = {int(historical)}\nCurrent check: {other} for {request} = "
    )
    example = start + env.suffix(transport, "amber", 1)
    right = f"\nComplete the JSON in this format: {example}\n"
    return left, [
        right
        + f"Send {request} via {preferred} if possible, otherwise via {other}.\n"
        + start,
        right
        + f"Use {preferred}. Send as many as allowed, up to {request}.\n"
        + start
        + forced(transport, preferred),
    ]


def report():
    import rtm_repair_memolane_cases as cases

    d = cases.build()
    keys = ("transport", "site", "preferred", "other", "cap", "request", "historical")
    left, right = zip(
        *(prompt(*[d[k][i].item() for k in keys]) for i in range(32)), strict=True
    )
    for values in (np.asarray(left), np.asarray(right)):
        np.testing.assert_array_equal(values[::2], values[1::2])
    np.testing.assert_array_equal(d["fresh"][::2], ~d["fresh"][1::2])
    return {
        "run": 8023,
        "registration": REG,
        "sources": [],
        "layout": "Transport, site, preferred, old and current switches. Decoder sees left, a separate 0/1/? token, then right for full request or fixed preferred lane. The old and now switches are scoring-only.",
    }, {**d, "left": np.array(left), "right": np.array(right)}


if __name__ == "__main__":
    io.save(DEST, *report())
