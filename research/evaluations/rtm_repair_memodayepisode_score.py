"""R8672. Compare experience-conditioned choices against the old frozen reader."""

import rtm_repair_memodayepisode_data as data
from rtm_repair_memodaystatus_score import evaluate


def report():
    out = evaluate(data, 8667, 866702)
    lower = out["interval"][..., 0]
    out["episode"] = ((out["delta"][:, :, 8] >= 0.05) & (lower[:, :, 8] > 0)).all(1)
    out["unique"] &= out["better"][:, :, 12].all(1)
    return {
        "run": 8672,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in range(8668, 8672)],
        "arms": data.ARMS,
        "layout": "Same metrics as R8662. Compare to previous frozen no-episode reader on the new instructions and to dictionary-aware direct control.",
    }, out


if __name__ == "__main__":
    data.io.save(data.file(8672, "score"), *report())
