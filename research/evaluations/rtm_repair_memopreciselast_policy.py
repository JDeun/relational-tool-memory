"""R7891. Replicate the previous one-query placement policy on unseen tools."""

import rtm_repair_memoprecise_data as src
import rtm_repair_memoreviselatest_policy as timing
import rtm_repair_memoreviseprobe_policy as probe

io, PINS = src.io, src.PINS
REG = "ff5356d4aa7ebfc8934ba56f73c79cfd5414776c"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memopreciselast-{label}.json"


DEST = file(7891, "policy")


def policy(d):
    x = probe.policy(
        d["trainRuns"], {k: d[k][..., :19] for k in ("trainKey", "testKey")}
    )
    return dict(**timing.policy(x), coef=x["coef"], ability=x["ability"])


def report():
    return {
        "run": 7891,
        "registration": REG,
        "sources": [PINS[7882]],
        "policies": timing.NAMES,
        "layout": "R7876 schedules for new tools. Reuse original 19 numbers per channel for selection.",
    }, policy(io.load(src.DEST, PINS[7882]))


if __name__ == "__main__":
    io.save(DEST, *report())
