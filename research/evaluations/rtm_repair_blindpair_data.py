"""R7153. Eight unseen pairs, two historical inputs per language and fresh requests."""

import rtm_repair_tagbank_data as prior

io, PINS, MODELS, STATES = prior.io, prior.PINS, prior.MODELS, prior.STATES
REG = "8463d374042b717e306c54be4908657661111c91"
SEEDS = (715301, 715302, 715303)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-blindpair-{label}.json"


DEST = file(7153, "data")


def challenge(previous):
    from unicodedata import normalize

    import rtm_repair_blindpair_tools as tools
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
    data = prior.panel(values, seeds=SEEDS, tools=tools)
    gram, cross = kernel(
        data["historyExample"], data["example"], data["index"][:, :2].copy()
    )
    return dict(
        data, gram=gram, cross=cross, beta=previous["beta"], general=previous["general"]
    )


def report():
    import rtm_repair_followon_data as previous

    old = io.load(previous.DEST, PINS[7141])
    return {
        "run": 7153,
        "registration": REG,
        "sources": [PINS[7141]],
        "seeds": SEEDS,
        "layout": "Eight new tool pairs. Two slots per tool pair with two archive inputs, each receiving both responses, plus eight requests per slot. Original projection coefficients and bypass prompts.",
    }, challenge(old)


if __name__ == "__main__":
    io.save(DEST, *report())
