"""R7012. Lock the role decoder, sign decoder and held-out operations."""

import numpy as np
import rtm_repair_transferpanel_data as dev

io, PINS, MODELS = dev.io, dev.PINS, dev.MODELS
SEED = 701207
REG = "42adc0fbd303d03ff7588f2290ce161cebe9e4eb"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-rolepanel-{label}.json"


DEST = file(7012, "data")


def keys():
    return dev.previous.parent.base.keys(SEED)


def check(previous, panel):
    for field in ("inputs", "outputs"):
        if np.isin(panel[field], previous[field]).any():
            raise ValueError("Overlapping probe")
    old = {p.splitlines()[2] for p in previous["route"].ravel()}
    if any(s.splitlines()[2] in old for s in panel["route"].ravel()):
        raise ValueError("Overlapping request")


def report():
    import rtm_repair_rolepanel_tools as tools
    import rtm_repair_roletrust_policy as policy
    from rtm_repair_rolepanel_en import EN
    from rtm_repair_rolepanel_ko import KO

    meta, data = dev.previous.build(EN, KO, tools, SEED)
    old = io.load(dev.DEST, PINS[7000])
    check(old, data)
    check(io.load(dev.previous.DEST, PINS[6988]), data)
    data["weights"] = old["weights"]
    data["coef"] = io.load(policy.DEST, PINS[7009])["coef"]
    meta.update(
        run=7012,
        registration=REG,
        methods=policy.METHODS,
        sources=[*meta["sources"], *(PINS[n] for n in (6988, 7000, 7009))],
        layout="Fresh R6988-format bilingual tickets. Sign weights from R7000 and role slopes from R7009, unchanged.",
    )
    return meta, data


if __name__ == "__main__":
    io.save(DEST, *report())
