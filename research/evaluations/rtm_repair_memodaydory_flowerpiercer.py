"""FLOWERPIERCER. Independent transfer to commands separated by 90 degrees."""

import json

import rtm_repair_memodaydory_grassquit as q

START = 14102801
ANGLE = 45

if __name__ == "__main__":
    print(json.dumps(q.run(START, ANGLE), sort_keys=True, separators=(",", ":")))
