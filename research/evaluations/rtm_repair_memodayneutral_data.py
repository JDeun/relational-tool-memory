"""Counterfactual control for two existing source tasks."""

import rtm_regex_alert as io
import rtm_repair_memodaybranch_data as branch
import rtm_repair_memodaytransfer_data as transfer
from rtm_prefix_locks import PINS

STUDIES = ((branch, 8743), (transfer, 8753))

REG = "5797769a4560d1f94db1c012419aeb0af5a62c8a"
NAMES = ("policy", "score", "verify")


def file(n, label):
    if n not in range(8795, 8798) or label != NAMES[n - 8795]:
        raise ValueError("Invalid neutral-cache study")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayneutral-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 8795]), PINS[n])
