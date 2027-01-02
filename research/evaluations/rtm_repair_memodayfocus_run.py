"""R8704/5. Pair the hidden interventions before applying the training loss."""

import sys
from pathlib import Path

import rtm_repair_memodayfocus_data as data
from rtm_repair_memodayepisode_sql import factors
from rtm_repair_memodayfocus_fit import fit
from rtm_repair_memodaystatus_run import run
from rtm_repair_memodaysubject_run import paired

if __name__ == "__main__":
    run(
        sys.argv[1],
        *(Path(s) for s in sys.argv[2:5]),
        *sys.argv[5:],
        config=data,
        first=8702,
        history=factors,
        extension=paired,
        trainer=fit,
    )
