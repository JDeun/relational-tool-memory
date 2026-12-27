"""PALMCHAT. Independent calibration and validation on fresh populations."""

import json

import rtm_repair_memodaydory_parula as p

SEEDS = range(24201001, 24201025)

if __name__ == "__main__":
    print(json.dumps(p.study(SEEDS), sort_keys=True, separators=(",", ":")))
