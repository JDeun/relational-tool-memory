"""R8122. Train on all four changes, test two request registers on the same receipts."""

import numpy as np
import rtm_repair_memotopic_data as first

io, PINS, MODELS = first.io, first.PINS, first.MODELS
REG = "e69ab0823a27a531fde601a5c000f535bc95f611"
SEED = 812201
ARMS = (
    "slot",
    "single",
    "off",
    "external",
    "noJoint",
    "noIndividuals",
    "flipPast",
    "restore",
)
CAPTURE_LAYOUT = "Ordered raw logits for 512 plain and 512 contrastive southern requests. Both request texts, preferred lane, public approvals. Training states saved separately for paired write, single write and paired output projection. Frozen service selection uses 1 and 2."
VISIBLE = (
    "keys",
    "site",
    "preferred",
    "transport",
    "cards",
    "query",
    "steps",
    "general",
    "train",
)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memopairwrite-{label}.json"


DEST = file(8122, "data")


def public(d):
    if (
        d["keys"].shape != (1536, 8)
        or not (d["site"][:512] == "north").all()
        or not (d["site"][512:] == "south").all()
        or d["train"].shape != (512,)
        or not np.isin(d["train"], (6, 7)).all()
    ):
        raise ValueError("Invalid split")
    if (
        d["steps"].shape != (64, 16)
        or not (np.sort(d["steps"].reshape(2, -1), axis=1) == np.arange(512)).all()
    ):
        raise ValueError("Invalid northern schedule")
    return {k: d[k].copy() for k in VISIBLE}


def report():
    from rtm_repair_memodrift_en import PAIRS as en
    from rtm_repair_memodrift_ko import PAIRS as ko
    from rtm_repair_memodriftpair_data import VISIBLE as fields
    from rtm_repair_memodriftpair_data import panel
    from rtm_repair_memopairwrite_en import PAIRS as hard_en
    from rtm_repair_memopairwrite_ko import PAIRS as hard_ko
    from rtm_repair_memotopic_text import NORTH

    a = panel("north", NORTH, SEED)
    b = panel("south", en + ko, SEED + 1)
    c = panel("south", hard_en + hard_ko, SEED + 1)
    for k in b.keys() - {"query"}:
        np.testing.assert_array_equal(b[k], c[k])
    rng = np.random.default_rng(SEED + 2)
    d = {k: np.concatenate([row[k] for row in (a, b, c)]) for k in (*fields, "match")}
    d.update(
        train=np.repeat(a["target"][:, :, None, :], 2, axis=2).reshape(-1),
        target=b["target"],
        allowed=b["allowed"],
        general=io.load(first.DEST, PINS[8086])["general"],
        steps=np.stack([rng.permutation(512) for _ in range(2)]).reshape(-1, 16),
    )
    public(d)
    return {
        "run": 8122,
        "registration": REG,
        "seed": SEED,
        "sources": [PINS[8086]],
        "arms": ARMS,
        "layout": "Northern training, southern development and southern explicit distractor requests. Each panel is 32 pairs, 4 change states, 2 display orders and 2 requests. Common southern target and permissions are not public. Seeds +1 southern and +2 schedule.",
    }, d


if __name__ == "__main__":
    io.save(DEST, *report())
