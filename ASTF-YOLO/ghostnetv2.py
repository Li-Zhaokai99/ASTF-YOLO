"""GhostNetV2 modules for Ultralytics YOLO11 (tested with ultralytics==8.3.0).

GhostModuleV2: Ghost module with decoupled fully connected (DFC) attention, adapted from the public GhostNetV2
implementation (Tang et al., NeurIPS 2022). GhostStageV2 stacks n of them so that one yaml line can replace a C3k2 stage.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics.nn.modules.conv import Conv

__all__ = ["GhostModuleV2", "GhostStageV2"]


class GhostModuleV2(nn.Module):
    def __init__(self, inp, oup, kernel_size=1, ratio=2, dw_size=3, stride=1, args=1):
        super(GhostModuleV2, self).__init__()
        self.gate_fn = nn.Sigmoid()
        self.ages = args
        if self.ages == 1:
            self.oup = oup
            init_channels = math.ceil(oup / ratio)
            new_channels = init_channels * (ratio - 1)
            self.primary_conv = Conv(inp, init_channels, kernel_size, stride, kernel_size // 2)
            self.cheap_operation = Conv(init_channels, new_channels, dw_size, 1, dw_size // 2, g=init_channels, )

        elif self.ages == 2:
            self.oup = oup
            init_channels = math.ceil(oup / ratio)
            new_channels = init_channels * (ratio - 1)
            self.primary_conv = Conv(inp, init_channels, kernel_size, stride, kernel_size // 2)
            self.cheap_operation = Conv(init_channels, new_channels, dw_size, 1, dw_size // 2, g=init_channels, )
            self.short_conv = nn.Sequential(
                Conv(inp, oup, kernel_size, stride, kernel_size // 2),
                nn.Conv2d(oup, oup, kernel_size=(1, 5), stride=1, padding=(0, 2), groups=oup, bias=False),
                nn.BatchNorm2d(oup),
                nn.Conv2d(oup, oup, kernel_size=(5, 1), stride=1, padding=(2, 0), groups=oup, bias=False),
                nn.BatchNorm2d(oup),
            )

    def forward(self, x):
        if self.ages == 1:
            x1 = self.primary_conv(x)
            x2 = self.cheap_operation(x1)
            out = torch.cat([x1, x2], dim=1)
            return out[:, :self.oup, :, :]
        elif self.ages == 2:
            res = self.short_conv(F.avg_pool2d(x, kernel_size=2, stride=2))
            x1 = self.primary_conv(x)
            x2 = self.cheap_operation(x1)
            out = torch.cat([x1, x2], dim=1)
            return out[:, :self.oup, :, :] * F.interpolate(self.gate_fn(res), size=(out.shape[-2], out.shape[-1]),
                                                           mode='nearest')


class GhostStageV2(nn.Module):
    """n stacked GhostModuleV2 (DFC attention, mode 2 by default). yaml args: [c2, n, kernel, ratio, dw, stride, mode]."""

    def __init__(self, c1, c2, n=1, kernel_size=1, ratio=2, dw_size=3, stride=1, mode=2):
        super().__init__()
        blocks = [GhostModuleV2(c1, c2, kernel_size, ratio, dw_size, stride, mode)]
        blocks += [GhostModuleV2(c2, c2, kernel_size, ratio, dw_size, 1, mode) for _ in range(n - 1)]
        self.m = nn.Sequential(*blocks)

    def forward(self, x):
        return self.m(x)
