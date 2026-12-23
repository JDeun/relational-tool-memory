"""R8553. Unseen bilingual bindings with repeated and corrected receipts."""

import numpy as np
import rtm_repair_memodayprofile_data as prior

io, PINS, MODELS, NAMES = prior.io, prior.PINS, prior.MODELS, prior.NAMES
REG = "2b8bc288084ae6c81b58172bd5ed7110bf39dc76"
ARMS = ("direct", "directChoice", "internal", "internalTable")
SHUFFLE = 855301
SEED = 855303


def file(n, label):
    if n not in range(8553, 8560) or label != NAMES[n - 8553]:
        raise ValueError("Unknown run")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayreuse-{label}.json"


def read(n):
    if n not in range(8553, 8560):
        raise ValueError("Unknown run")
    return io.load(file(n, NAMES[n - 8553]), PINS[n])


def panel():
    rng = np.random.default_rng(SEED)
    order = np.stack([rng.permutation(32)[:5] for _ in range(256)])
    return order, prior.schedule(rng, 256)


def report():
    import rtm_repair_memodayanchor_data as anchor
    import rtm_repair_memodaycontext_data as context
    import rtm_repair_memodaydual_data as dual
    import rtm_repair_memodaykeys_data as keys
    from rtm_repair_memodayanchor_names import normalize
    from rtm_repair_memodayreuse_text import bank, places

    permutation = np.random.default_rng(SHUFFLE).permutation(256)
    p, n = np.array(bank())[permutation], np.array(places())[permutation]
    marked = [normalize(x, pair)[0] for x, pair in zip(p, n, strict=True)]
    from rtm_repair_memodaycontext_text import _TEST
    from rtm_repair_memodaycontext_text import bank as old_bank

    old_names = np.array(
        [pair for en, ko, _, _ in _TEST for pair in (en, ko) for _ in range(4)]
    )
    original = old_bank("test")
    if set(original) != set(context.read(8518)["prompts"]):
        raise ValueError("Unexpected first bank")
    known = {normalize(x, pair)[0] for x, pair in zip(original, old_names, strict=True)}
    past = [anchor.read(8525), dual.read(8532), keys.read(8539)]
    if (
        len(set(p)) != 256
        or len(set(marked)) != 128
        or (set(marked) & known)
        or any(set(marked) & (set(x["trainMarked"]) | set(x["marked"])) for x in past)
    ):
        raise ValueError("Expected unseen normalized policy families")
    if set(n.flatten()) & set(old_names.flatten()) or any(
        set(n.flatten())
        & (set(x["places"].flatten()) | set(x["trainPlaces"].flatten()))
        for x in past
    ):
        raise ValueError("Old place name")
    order, schedule = panel()
    return {
        "run": 8553,
        "registration": REG,
        "sources": [PINS[n] for n in (8518, 8525, 8532, 8539)],
        "shuffle": SHUFFLE,
        "seed": SEED,
        "arms": ARMS,
        "layout": "Policy text, place pair, five selected orders repeated across three receipt versions, rotated execution order. No target codes.",
    }, {"prompts": p, "places": n, "orders": order, "schedule": schedule}


if __name__ == "__main__":
    io.save(file(8553, "data"), *report())
