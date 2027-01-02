"""R8941. Reuse the original museum and performance workload for a cost probe."""

import rtm_regex_alert as io
from rtm_prefix_locks import PINS

REG = "3fcfcfc5ba5cb35803aba7ce8301814806d3d7b1"
MODELS = ("qwen", "gemma")
NAMES = ("data", "extra", "qwen", "gemma", "policy", "score", "verify")
ARMS = ("direct", "routed", "earlyDirect", "earlyRouted", "conditional")


def file(n, label):
    if n not in range(8941, 8948) or label != NAMES[n - 8941]:
        raise ValueError("Unknown budget step")
    return (
        io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaybudgetexit-{label}.json"
    )


def read(n):
    return io.load(file(n, NAMES[n - 8941]), PINS[n])


def labels():
    from rtm_repair_memodayanchorread_data import labels as original

    return original()


def report():
    from rtm_repair_memodayimpact_data import read as previous

    frozen = previous(8934)
    return {
        "run": 8941,
        "registration": REG,
        "sources": [PINS[8934]],
        "layout": "Reused questions, report pairs and two frozen probes per backbone. No previous answers or logits supplied to routing.",
    }, {k: v for k, v in frozen.items() if k not in ("plain", "weights")}


if __name__ == "__main__":
    io.save(file(8941, "data"), *report())
