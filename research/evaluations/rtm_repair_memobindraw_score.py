"""R8300. Compare textual and internal role detectors and cross them with each reader."""

import numpy as np
import rtm_repair_memobindraw_policy as p
from rtm_repair_memobindraw_metrics import metrics

io, PINS = p.io, p.PINS
LOCK = "7a5735c96b27efb83226d7f392aa87a5d204f7cbdd2e8256453a0d28887f2e8d"
COMMIT = "77e0493983b19dd68595df2c33eede915e19c9e1"
DEST = p.file(8300, "score")


def report():
    if LOCK != PINS.get(8299):
        raise ValueError("Missing frozen predictions")
    h = io.load(p.DEST, LOCK)
    z = io.load(p.p.file(8297, "score"), PINS[8297])
    reply = io.load(p.p.p.file(8276, "score"), PINS[8276])["reply"]
    direct = h["actions"][np.arange(2)[:, None], np.arange(128), reply]
    rows = [
        metrics(
            h["allow"][j, z["ix"]],
            z["active"][j],
            direct[j],
            z["target"][j],
            z["template"],
        )
        for j in range(2)
    ]
    data = p.h.stack(rows)
    data["internal"] = z["passed"] & data["passes"].all(1)
    data["abstain"] = np.asarray((h["lex"] == 0).sum())
    return {
        "run": 8300,
        "registration": p.REG,
        "sources": [PINS[n] for n in (8276, 8297, 8299)],
        "commit": COMMIT,
        "freeze": LOCK,
        "layout": "Paired gate and joint action success. Compare the strongest text and direct controls inside each bootstrap sample.",
    }, data


if __name__ == "__main__":
    io.save(DEST, *report())
