"""R8706. Lock all decisions including the identical-task frozen predecessor."""

import rtm_repair_memodayfocus_data as data
from rtm_repair_memodaysubject_policy import evaluate


def report():
    return evaluate(data, 8702, previous=True)


if __name__ == "__main__":
    data.io.save(data.file(8706, "policy"), *report())
