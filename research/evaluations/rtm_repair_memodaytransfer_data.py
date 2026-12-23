"""R8753. Lockers behind two tools, noisy receipts and changed versions."""

import rtm_repair_memodaybranch_data as prior

io, PINS, NAMES, MODELS, ARMS = (
    prior.io,
    prior.PINS,
    prior.NAMES,
    prior.MODELS,
    prior.ARMS,
)
REG = "431ae63331a127051cb30e2503d6ed32881c4e52"
AUDITS = ("changedOrConflict", "conflict", "random")


def file(n, label):
    if n not in range(8753, 8760) or NAMES[n - 8753] != label:
        raise ValueError("Invalid transfer trial")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaytransfer-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 8753]), PINS[n])


def report():
    from rtm_repair_memodaytransfer_service import inputs

    return {
        "run": 8753,
        "registration": REG,
        "sources": [],
        "audits": AUDITS,
        "seeds": [875301, 875302],
        "layout": "Shared historical and current offers, changed-version flag and 24 queried outcomes per policy. No source bits or held-out outcomes from the simulator.",
    }, inputs()


if __name__ == "__main__":
    io.save(file(8753, "data"), *report())
