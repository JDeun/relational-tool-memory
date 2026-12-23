"""R8688. Freeze raw requests, training notices and rotating order without responses."""

import rtm_repair_memodaysubject_data as prior

REG = "8b4eddb6a48144916b9d57ee0725a82534747134"
io, PINS, MODELS, NAMES = prior.io, prior.PINS, prior.MODELS, prior.NAMES
ARMS = ("symmetric", "single", "roleHidden001", "roleText1")
COLUMNS = (0, 7, 16, 13)


def file(n, label):
    if n not in range(8688, 8695) or NAMES[n - 8688] != label:
        raise ValueError("Unknown full request timing study")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayfresh-{label}.json"


def read(n):
    if n not in range(8688, 8695):
        raise ValueError("Unknown run")
    return io.load(file(n, NAMES[n - 8688]), PINS[n])


def report():
    x = prior.read(8681)
    old = prior.read(8683)
    out = {k: x[k] for k in ("test", "train", "trainSwap")}
    return {
        "run": 8688,
        "registration": REG,
        "sources": [PINS[8681], PINS[8683]],
        "layout": "Unencoded text. Test partner must be generated online. R8683 request order and first complete pass of the balanced schedule.",
    }, {**out, "order": old["paired_order"], "plan": old["paired_plan"][:32]}


if __name__ == "__main__":
    io.save(file(8688, "data"), *report())
