"""R8860. Reuse the R8853 report texts and display order, without outcomes."""

import rtm_repair_memodaynotice_data as notice

io, PINS, NAMES, MODELS = notice.io, notice.PINS, notice.NAMES, notice.MODELS
REG = "545c837f10a91e6c7b8d003775365283ac368bcb"
ARMS = ("direct", "rebuild", "reuse", "explicit", "off", "fused")


def file(n, label):
    if n not in range(8860, 8867) or NAMES[n - 8860] != label:
        raise ValueError("Invalid cache lifetime study")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaylifetime-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 8860]), PINS[n])


def labels():
    """Preserve the original question order for subsequent scoring."""
    return notice.labels()


def report():
    public = notice.read(8853)
    return {
        "run": 8860,
        "registration": REG,
        "sources": [PINS[8853]],
        "layout": (
            "R8853 questions, report pairs and display flags in original order. "
            "The same bilingual panel is reused for a sequential timing experiment."
        ),
    }, {key: public[key] for key in ("questions", "reports", "display")}


if __name__ == "__main__":
    io.save(file(8860, "data"), *report())
