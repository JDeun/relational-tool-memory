"""R7186. Eight new pairs, two historical inputs per language and fresh requests."""

import rtm_repair_tagbank_data as prior

io, PINS, MODELS, STATES = prior.io, prior.PINS, prior.MODELS, prior.STATES
REG = "08f5020603b41965a4f234d84b3d1a03619fd84a"
SEEDS = (718601, 718602, 718603)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-latepair-{label}.json"


DEST = file(7186, "data")


def challenge(previous, *, tools=None, seeds=SEEDS):
    from unicodedata import normalize

    if tools is None:
        import rtm_repair_latepair_tools as tools
    from rtm_repair_reliant_kernel import kernel

    def key(x):
        return "".join(normalize("NFC", x).casefold().split())

    values = tools.bank()
    seen = {
        key(x) for field in ("example", "historyExample") for x in previous[field].flat
    }
    new = {
        key(z)
        for g, row in enumerate(values)
        for x in row
        for z in (x, tools.execute(g, 0, x), tools.execute(g, 1, x))
    }
    if len(new) != 480 or seen & new:
        raise ValueError("Repeated literal")
    data = prior.panel(values, seeds=seeds, tools=tools)
    gram, cross = kernel(
        data["historyExample"], data["example"], data["index"][:, :2].copy()
    )
    return dict(
        data, gram=gram, cross=cross, beta=previous["beta"], general=previous["general"]
    )


def report():
    import rtm_repair_querybank_data as previous

    old = io.load(previous.DEST, PINS[7168])
    return {
        "run": 7186,
        "registration": REG,
        "sources": [PINS[7168]],
        "seeds": SEEDS,
        "layout": "Eight new tool pairs. Two slots per tool pair with two archive inputs, each receiving both responses, plus eight requests per slot. Original projection coefficients and bypass prompts.",
    }, challenge(old)


if __name__ == "__main__":
    io.save(DEST, *report())
