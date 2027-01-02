"""FLASHER. Independent replication of joint instrument and transition learning."""

import json

from rtm_repair_memodaydory_leatherjacket import report

if __name__ == "__main__":
    print(
        json.dumps(
            report(2804001, [1, 1, 2, 3, 5, 8, 13, 21], 256, 768),
            sort_keys=True,
            allow_nan=False,
        )
    )
