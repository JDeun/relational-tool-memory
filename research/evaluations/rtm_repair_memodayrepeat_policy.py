"""R8487. Repeat the third-diagnostic prediction protocol on new streams."""

import rtm_repair_memodayrepeat_data as data
from rtm_repair_memodaythird_policy import evaluate


def report():
    return evaluate(data, 8483)


if __name__ == "__main__":
    data.io.save(data.file(8487, "policy"), *report())
