"""R6753. Apply the registered decision step to the held bilingual instructions."""

import rtm_repair_allswap_decision as step
from rtm_repair_allswap_score import file, io

if __name__ == "__main__":
    io.save(file(6753, "held-decision"), *step.report(held=True))
