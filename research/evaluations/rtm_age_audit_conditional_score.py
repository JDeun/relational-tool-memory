"""R1553. Replay conditional and reliability adjustments on the same receipts."""

import argparse

import rtm_age_audit_conditional as experiment
import rtm_age_audit_trust_score as scorer
import torch

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("lock")
    torch.set_num_threads(1)
    result = scorer.run(parser.parse_args().lock, experiment)
    result["parent"] = experiment.PARENT
    scorer.seal.b.decoder.print_report(result)
