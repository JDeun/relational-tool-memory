"""R6752. Apply the registered verify step to the held bilingual instructions."""

import rtm_repair_allswap_verify as step
from rtm_repair_allswap_score import file, io

if __name__ == "__main__":
    io.save(file(6752, "held-verify"), *step.report(held=True))
