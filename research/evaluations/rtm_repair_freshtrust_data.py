"""R7132. Disjoint queries with fixed coefficients learned from other operations."""

import rtm_repair_tagbank_data as prior

io, PINS, MODELS, STATES = prior.io, prior.PINS, prior.MODELS, prior.STATES
REG = "e6ace807474b0a66cf051308dcc3a0bcb8c5017f"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-freshtrust-{label}.json"


DEST = file(7132, "data")
SEEDS = (713201, 713202, 713203)


def report():
    from unicodedata import normalize

    import rtm_repair_farbank_data as previous
    import rtm_repair_farbank_tools as tools
    import rtm_repair_orientfit_fit as learned
    from rtm_repair_freshtrust_inputs import bank
    from rtm_repair_reliant_kernel import kernel

    def keys(d):
        return {
            "".join(normalize("NFC", x).casefold().split())
            for field in ("historyExample", "example")
            for x in d[field].flat
        }

    fit = io.load(learned.DEST, PINS[7126])
    recent = io.load(previous.DEST, PINS[7117])
    data = prior.panel(bank(), seeds=SEEDS, tools=tools)
    if keys(recent) & keys(data):
        raise ValueError("A literal was used in the previous experiment")
    gram, cross = kernel(
        data["historyExample"], data["example"], data["index"][:, :2].copy()
    )
    return {
        "run": 7132,
        "registration": REG,
        "sources": [PINS[7117], PINS[7126]],
        "seeds": SEEDS,
        "layout": "R7117 functions with new historical and live inputs. Seeds for values, roles and display. Gram within each group-language slot by channel and historical episode pair. Cross by ticket, channel and historical episode. No signed assignments enter the kernels.",
    }, dict(data, general=recent["general"], beta=fit["beta"], gram=gram, cross=cross)


if __name__ == "__main__":
    io.save(DEST, *report())
