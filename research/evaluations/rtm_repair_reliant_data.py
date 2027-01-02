"""R7108. Replace both historical and live literals, keeping the task fixed."""

import rtm_repair_tagbank_data as prior

io, PINS, MODELS, STATES = prior.io, prior.PINS, prior.MODELS, prior.STATES
REG = "ab9c7acf40dfca7bcd3f4e5c5676e0b2fef0a0e9"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-reliant-{label}.json"


DEST = file(7108, "data")
SEEDS = (710801, 710802, 710803)


def report():
    from unicodedata import normalize

    from rtm_repair_reliant_inputs import bank
    from rtm_repair_reliant_kernel import kernel

    def keys(d):
        return {
            "".join(normalize("NFC", x).casefold().split())
            for field in ("historyExample", "example")
            for x in d[field].flat
        }

    old = io.load(prior.DEST, PINS[7096])
    data = prior.panel(bank(), seeds=SEEDS)
    if keys(old) & keys(data):
        raise ValueError("A literal was used in the previous experiment")
    gram, cross = kernel(
        data["historyExample"], data["example"], data["index"][:, :2].copy()
    )
    return {
        "run": 7108,
        "registration": REG,
        "sources": [PINS[7096]],
        "seeds": SEEDS,
        "layout": "R7096 functions with new historical and live inputs. Seeds for values, roles and display. Gram within each group-language slot by channel and historical episode pair. Cross by ticket, channel and historical episode. No signed assignments enter the kernels.",
    }, dict(data, general=old["general"], gram=gram, cross=cross)


if __name__ == "__main__":
    io.save(DEST, *report())
