"""R975. Compare task and cause supervision on identical input histories."""

import rtm_retention_task as task
import torch

DIGEST = "7a94f4b9089da3d7a6afcf19c8940a46a5287add32c3303493fd86ed4e2e0a86"

if __name__ == "__main__":
    torch.set_num_threads(1)
    task.b.decoder.print_report(
        task.older.report(task.path, DIGEST, task.older.DIGEST, "974-balanced", 975)
    )
