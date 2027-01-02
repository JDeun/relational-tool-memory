"""R8703. Freeze old weights, current probes and history, without current labels."""

import rtm_repair_memodayfocus_data as data
from rtm_repair_memodayepisode_sql import generate as history
from rtm_repair_memodaystatus_sql import generate


def report():
    public, _ = generate(870202, 32)
    archived = history(870203, data.permutation())
    before = data.prior.read(8682)
    for i, name in enumerate(data.MODELS):
        public[name + "_internal_v"] = before[name + "_internal_v"]
        public[name + "_original"] = data.prior.read(8683 + i)["w"]
    return {
        "run": 8703,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8682, 8683, 8684)],
        "seeds": [870202, 870203],
        "layout": "Same training signs and writers. Compare against the frozen unpaired fit on identical new prompts and order evidence.",
    }, {**public, **archived, "trainY": before["trainY"]}


if __name__ == "__main__":
    data.io.save(data.file(8703, "extra"), *report())
