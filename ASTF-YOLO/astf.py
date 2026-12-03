ASTF: Adaptive Small-Target Fusion.

The source of this module will be released after the paper is accepted.
The module is specified in the paper (Section 3.5, Eqs. 10-15, Algorithm 1).

import torch.nn as nn

__all__ = ["ASTF"]


class ASTF(nn.Module):
    "Placeholder: the implementation will be released after acceptance."

    def __init__(self, *args, **kwargs):
        super().__init__()
        raise NotImplementedError(
            "The ASTF module will be released after the paper is accepted."
            "GhostStageV2 and DySample (astf_yolo/ghostnetv2.py, astf_yolo/dysample.py) are available now."
        )
