"""Train on the joint event of the two independently acquired reports."""

import json

import rtm_repair_memodaydory_velvetgull as v

SEEDS = range(60001001, 60001003)


def study(seeds=SEEDS):
    v.torch.set_num_threads(1)
    return [v.trial(i, joint=True) for i in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
