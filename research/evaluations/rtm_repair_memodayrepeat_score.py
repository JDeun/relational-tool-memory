"""R8488. Repeat the paired third-diagnostic scoring protocol."""

import rtm_repair_memodayrepeat_data as data
from rtm_repair_memodaythird_score import evaluate


def report():
    return evaluate(data, 8483)


if __name__ == "__main__":
    data.io.save(data.file(8488, "score"), *report())
