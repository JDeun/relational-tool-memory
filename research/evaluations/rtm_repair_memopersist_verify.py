"""R7935. Independently replay the frozen readers on the confirmation panel."""

from rtm_repair_memoparallel_verify import verify


def report(*, save=False):
    import rtm_repair_memopersist_data as src

    sources = (7930, 7931, 7932, 7933, 7934)
    labels = ("data", *src.MODELS, "policy", "score")
    d, q, g, z, y = (
        src.io.load(src.file(n, label), src.PINS[n])
        for n, label in zip(sources, labels, strict=True)
    )
    result = verify(d, (q, g), z, y)
    meta = {
        "run": 7935,
        "registration": src.REG,
        "sources": [src.PINS[n] for n in sources],
        "layout": "Rebuild the new observation features, rederive the original trust and target masses, solve the ridge by QR, and check live and restored votes, audit mixtures, accuracy and general prompts.",
    }
    if save:
        src.io.save(src.file(7935, "verify"), meta, result)
    return meta, result


if __name__ == "__main__":
    report(save=True)
