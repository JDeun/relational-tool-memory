"""R8707. Evaluate two-language transfer under an equal training-row budget."""

import rtm_repair_memodayfocus_data as data
from rtm_repair_memodayfocus_grade import grade
from rtm_repair_memodaysubject_score import evaluate


def report():
    meta, out = evaluate(data, 8702, 870202, grade)
    d = out["delta"][..., -1]
    lower = out["interval"][..., -1, 0]
    out["focusGain"] = (
        (d[:, 0] >= 0.02)
        & (d[:, 1] >= 0.04)
        & (lower[:, :2] > 0).all(1)
        & (lower[:, 2] > -0.01)
    )
    meta["layout"] = (
        "18 arms. focusGain measures paired training vs previous symmetric RTM; improved compares the new paired vs single readout. Within-language family resampling. Timings exclude encoding and SQL."
    )
    return meta, out


if __name__ == "__main__":
    data.io.save(data.file(8707, "score"), *report())
