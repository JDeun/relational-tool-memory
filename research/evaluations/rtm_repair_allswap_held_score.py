"""R6751. Apply the registered score step to the held bilingual instructions."""

import rtm_repair_allswap_score as step
from rtm_repair_allswap_score import file, io

if __name__ == "__main__":
    io.save(file(6751, "held-score"), *step.report(held=True))
