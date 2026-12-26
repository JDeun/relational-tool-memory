"""R8484. Execute the additional queries after preregistered allocation."""

import rtm_repair_memodayrepeat_data as data
from rtm_repair_memodaythird_extra import evaluate


def report():
    return evaluate(data, 8483)


if __name__ == "__main__":
    data.io.save(data.file(8484, "extra"), *report())
