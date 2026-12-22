"""R8234. Reveal one local outcome only after locking all six policies."""

import numpy as np
import rtm_repair_memomentor_data as p
from rtm_repair_memobranchrisk_policy import DEST as SIXTH
from rtm_repair_memodispute_score import outcomes, response, submit
from rtm_repair_memomentor_metrics import interference, metrics
from rtm_repair_memomentor_routing import routing
from rtm_repair_memoplaceone_policy import DEST as THIRD
from rtm_repair_memoruleview_policy import DEST as SECOND
from rtm_repair_memoselectreport_policy import DEST as FIFTH
from rtm_repair_memowritescope_policy import DEST as FOURTH

io, PINS = p.io, p.PINS
LOCK = "a6867596d422fbff70632eaf60c1d0762f8e5e44cc7e837d2e6f0866799884a0"
SECOND_LOCK = "b8426c3c3668fafeb0fddcfb3ab35e2f828e887cde6bd16e9e48a7fb778b8ecc"
THIRD_LOCK = "57cde65b7b4c4c50f0bd26abb25817d83c20d403f7bc0c470a559513a063727c"
FOURTH_LOCK = "6629fd83144b75ea8d5cd8f97372077f4897c1a1342f826bb857aa9a80ca018c"
FIFTH_LOCK = "12f397221a29265496a0774cf2675161284542c3ae5e8488d9b02daf0d27f529"
SIXTH_LOCK = "3d6c558ee6185d4d69f541308695820347e90013ebc878657d9bf0917bdb7f56"
COMMIT = "e1038d36f7c229cdc4f389cf13324f5a2d58b078"
DEST = p.file(8234, "score")


def report():
    if (
        PINS.get(8233) != LOCK
        or PINS.get(8236) != SECOND_LOCK
        or PINS.get(8242) != THIRD_LOCK
        or PINS.get(8245) != FOURTH_LOCK
        or PINS.get(8248) != FIFTH_LOCK
        or PINS.get(8251) != SIXTH_LOCK
    ):
        raise ValueError("All policies must be frozen")
    h = io.load(p.file(8233, "policy"), LOCK)
    io.load(SECOND, SECOND_LOCK)
    io.load(THIRD, THIRD_LOCK)
    io.load(FOURTH, FOURTH_LOCK)
    io.load(FIFTH, FIFTH_LOCK)
    io.load(SIXTH, SIXTH_LOCK)
    d = io.load(p.DEST, PINS[8230])
    source = io.load(p.old.old.DEST, PINS[8167])
    reply, keep, kind, group = response(d, h, source, submit, seed=p.SEED)
    a = outcomes(h["actions"], reply)
    target = p.old.old.answers(d["bits"][128:], kind)
    np.testing.assert_array_equal(
        target[None].repeat(2, axis=0)[~keep].reshape(2, 128), reply
    )
    z = metrics(a, target, keep, group, h["restored"], h["general"])
    routes = routing(
        h["scores"][..., :3, :], reply, target, keep, a, group, h["states"]
    )
    summary = {"route_" + k: v for k, v in routes.items()}
    summary["qualified"] = (
        z["internal"] & routes["betterAction"] & routes["betterSelection"]
    )
    active = interference(h["top"], h["kl"])
    return {
        "run": 8234,
        "registration": p.REG,
        "sources": [
            PINS[8167],
            PINS[8230],
            LOCK,
            SECOND_LOCK,
            THIRD_LOCK,
            FOURTH_LOCK,
            FIFTH_LOCK,
            SIXTH_LOCK,
        ],
        "commit": COMMIT,
        "freeze": LOCK,
        "layout": "Compare all seven unqueried selections and actions. The combined decision is qualified. Irrelevant active memory is evaluated separately on 120 unrelated prompts.",
    }, dict(
        reply=reply,
        keep=keep,
        kind=kind,
        group=group,
        target=target,
        **z,
        **active,
        **summary,
    )


if __name__ == "__main__":
    io.save(DEST, *report())
