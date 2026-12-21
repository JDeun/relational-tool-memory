"""R7117. Replace the operations along with all historical and live requests."""

import rtm_repair_tagbank_data as prior

io, PINS, MODELS, STATES = prior.io, prior.PINS, prior.MODELS, prior.STATES
REG = "3cb3c3683f14b72028fbd58078ccd893cb5f688c"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-farbank-{label}.json"


DEST = file(7117, "data")
SEEDS = (711701, 711702, 711703)


def report():
    from unicodedata import normalize

    import rtm_repair_farbank_tools as tools
    import rtm_repair_reliant_data as previous
    from rtm_repair_reliant_kernel import kernel

    def keys(d):
        return {
            "".join(normalize("NFC", x).casefold().split())
            for field in ("historyExample", "example")
            for x in d[field].flat
        }

    old = io.load(prior.DEST, PINS[7096])
    recent = io.load(previous.DEST, PINS[7108])
    data = prior.panel(tools.bank(), seeds=SEEDS, tools=tools)
    if (keys(old) | keys(recent)) & keys(data):
        raise ValueError("A literal was used in the previous experiment")
    gram, cross = kernel(
        data["historyExample"], data["example"], data["index"][:, :2].copy()
    )
    return {
        "run": 7117,
        "registration": REG,
        "sources": [PINS[7096], PINS[7108]],
        "seeds": SEEDS,
        "layout": "New functions with new historical and live inputs. Seeds for values, roles and display. Gram within each group-language slot by channel and historical episode pair. Cross by ticket, channel and historical episode. No signed assignments enter the kernels.",
    }, dict(data, general=old["general"], gram=gram, cross=cross)


if __name__ == "__main__":
    io.save(DEST, *report())
