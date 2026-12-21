"""R6627. Freeze both questions' readers on the same observed histories."""

import json

import numpy as np
import rtm_repair_replica_policy as replica
import rtm_repair_span_data as data

io = data.io
PINS = data.PINS
DEST = data.file(6627, "policy")
MODELS = replica.MODELS
HEADS = replica.HEADS
EXT = replica.EXT
MATCH = replica.MATCH
ROLES = ("action", "literal")
CONDITIONS = (2, 4, 5, 6)
SCENARIOS = tuple(replica.stream.SCENARIOS[i] for i in CONDITIONS)
PATH = (2, 16, 720)
SHAPE = (len(CONDITIONS), *PATH)


def check(packet, shapes):
    for key, shape in shapes.items():
        x = packet[key]
        if x.shape != shape or not np.isfinite(x).all():
            raise ValueError(f"Invalid {key}, expected finite {shape}")


def readers(packet, role, capture, family, neutral, coef, ticket, xy, output):
    """Use the role's own text and no-write logits. Keep one condition in memory."""
    u = replica.arm(packet, role)
    check(
        u,
        {
            "features": (48, 2, 6),
            "scale": (2, 6),
            "base": (48,),
            "gate": (48,),
            "q": (48,),
            "pure": (2, 48, 2),
            "margin": (2, *SHAPE),
            "external": (2, 2, *SHAPE),
        },
    )
    if np.any(u["scale"] <= 0) or np.any((u["q"] < 0) | (u["q"] > 1)):
        raise ValueError("Invalid feature scale or source weight")
    logits = capture["logits"][:96] if role == "action" else capture["literal_logits"]
    if logits.shape != (96, 2) or not np.isfinite(logits).all():
        raise ValueError("Expected two displays per ticket")
    scores = logits.astype(np.float64).reshape(48, 2, 2)
    gap = scores[..., 0] - scores[..., 1]
    np.testing.assert_array_equal(u["base"], (gap[:, 0] - gap[:, 1]) / 2)
    text = replica.prior.readers(u, neutral, family, coef)
    if text.shape != (10, 48) or not np.isfinite(text).all():
        raise ValueError("Invalid direct readers")
    for c in range(len(CONDITIONS)):
        # R6539 decisions expects a leading rule axis, here of length one.
        batch = {
            "margin": u["margin"][:, c],
            "external": u["external"][:, :, c],
            "base": u["base"],
            "pure": u["pure"],
        }
        decided = replica.old.decisions(
            batch, text, u["gate"], u["q"], ticket[c], xy[None, c]
        )
        if decided.shape != (2, 1, len(HEADS), *PATH) or decided.dtype != np.int8:
            raise ValueError("Invalid decision axes")
        output[:, :, c] = decided[:, 0]


def report():
    z = io.load(replica.trust.DEST, PINS[6591])
    family = io.load(data.file(6619, "data"), PINS[6619])["family"]
    parts = io.load(replica.stream.mass.previous.score.channel.DEST, PINS[6412])["part"]
    coef = io.load(replica.prior.DEST, PINS[6451])["coef"]
    check(
        z,
        {
            "ticket": (7, *PATH),
            "observed": (7, *PATH, 2),
            "weight": (2, 7, *PATH, 2),
            "gate": (2, 48),
        },
    )
    if family.shape != (48,) or family.dtype.kind not in "iu":
        raise ValueError("Expected one family index per ticket")
    np.testing.assert_array_equal(np.sort(family), np.repeat(np.arange(6), 8))
    if parts.ndim != 2 or parts.shape[1] != 2 or coef.shape != (2, 13):
        raise ValueError("Invalid evidence or direct coefficients")
    take = list(CONDITIONS)
    ticket = z["ticket"][take]
    observed = z["observed"][take]
    for indices, limit in ((ticket, 48), (observed, len(parts))):
        if (
            indices.dtype.kind not in "iu"
            or indices.min() < 0
            or indices.max() >= limit
        ):
            raise ValueError("Invalid ticket or history index")
    evidence = parts[observed]
    choice = np.empty((2, 2, 2, len(HEADS), *SHAPE), dtype=np.int8)
    for j, name in enumerate(MODELS):
        path = data.file(6625 + j, "apply-" + name)
        packet = io.load(path, PINS[6625 + j])
        meta = json.loads(path.read_text())
        # The acquisition digest is for the original seven-condition record.
        trace = {
            "gate": z["gate"][j],
            "weight": z["weight"][j],
            "ticket": z["ticket"],
            "observed": z["observed"],
        }
        if meta["traceDigest"] != replica.trace_digest(trace):
            raise ValueError("Acquired evidence mismatch")
        capture = io.load(data.file(6620 + j, name), PINS[6620 + j])
        neutral = io.load(
            replica.data.prior_data.file(6431 + j, "apply-" + name), PINS[6431 + j]
        )
        weight = trace["weight"][take]
        if np.max(np.abs(weight)) > 1:
            raise ValueError("Invalid trust coefficient")
        xy = (evidence * weight[..., None]).sum(-1)
        for r, role in enumerate(ROLES):
            readers(
                packet,
                role,
                capture,
                family,
                neutral,
                coef[j],
                ticket,
                xy,
                choice[j, :, r],
            )
        # The reader that ignores the question must agree across roles.
        index = HEADS.index("noFocus")
        np.testing.assert_array_equal(choice[j, :, 0, index], choice[j, :, 1, index])
    return {
        "run": 6627,
        "registration": data.REG,
        "sources": [
            PINS[n]
            for n in (6412, 6431, 6432, 6451, 6591, 6619, 6620, 6621, 6625, 6626)
        ],
        "models": MODELS,
        "roles": ROLES,
        "heads": HEADS,
        "conditions": CONDITIONS,
        "scenarios": SCENARIOS,
        "layout": "Signed choices by model, seed, role, reader, condition, population, path and time. Forced readers and role-specific off are frozen before applying any activation policy.",
    }, {"choice": choice}


if __name__ == "__main__":
    io.save(DEST, *report())
