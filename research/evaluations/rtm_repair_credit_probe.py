"""R6266. Select only the purchased branch of the earlier native receipt table."""

import rtm_repair_credit_policy as policy
import rtm_repair_notice_probe as old

data = policy.data
io = data.io
PINS = data.PINS
FREEZE = "9fc297b0712be9f33384239130b0674fd109c686"
DEST = data.file(6266, "probe")


def report():
    a = io.load(data.DEST, PINS[6262])
    p = io.load(policy.DEST, PINS[6265])
    z = io.load(old.DEST, PINS[6258])
    # R6258 outputs are a deterministic function of one receipt and old state.
    pred = z["outputs"][a["family"][:, None, None], p["choice"]]
    return {
        "run": 6266,
        "registration": data.REG,
        "freeze": FREEZE,
        "sources": [PINS[i] for i in (6258, 6262, 6265)],
        "layout": "Model, seed, arm, notice, links, observed count condition, prior pair, current pair and predicted settings. Cached R6258 probe responses, one selected per request.",
    }, {"prediction": pred}


if __name__ == "__main__":
    io.save(DEST, *report())
