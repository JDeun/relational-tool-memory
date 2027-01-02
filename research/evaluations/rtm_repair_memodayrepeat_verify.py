"""R8489. Replay the independent third-query replication."""

import rtm_repair_memodayrepeat_data as data
from rtm_repair_memodaythird_verify import evaluate


def report():
    return evaluate(data, 8483)


if __name__ == "__main__":
    data.io.save(data.file(8489, "verify"), *report())
