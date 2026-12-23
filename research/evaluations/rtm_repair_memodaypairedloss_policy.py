"""R9146. Compare readers on the exact same two observed branches."""

import numpy as np
import rtm_repair_memodaypairedloss_data as data
import rtm_repair_memodayreflect_linear as linear
from rtm_repair_memodayreflect_policy import combine


def evaluate(fit, raw, old):
    res = combine(fit, raw)
    reference = np.stack([linear.predict(x, old, "internal") for x in raw["signed"]])
    # At any phase a change of sign selects the other tenant's clean response.
    exchange = res["direction"] != res["direction"][0]
    which = exchange.astype(int) ^ np.arange(2)[None, :, None]
    previous = reference[which, np.arange(64)]
    scores = np.concatenate((res["scores"], previous[:, None]), axis=1)
    return {
        "scores": scores,
        "pred": (scores > 0).astype(int),
        "direction": res["direction"],
    }


def report():
    return {
        "run": 9146,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (9119, 9144, 9145)],
        "arms": data.ARMS,
        "layout": "Clean, damaged and restored by reader, tenant, policy-language and report. The final arm reads the same signed tensors with the original penalty-one weights.",
    }, evaluate(data.read(9144), data.read(9145), data.old.read(9119))


if __name__ == "__main__":
    data.io.save(data.file(9146, "policy"), *report())
