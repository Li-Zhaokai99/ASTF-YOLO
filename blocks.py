"""ASTF-YOLO custom modules for Ultralytics YOLO11 (tested layout: ultralytics==8.3.0).

 - GhostModuleV2 : GhostNetV2 Ghost module with DFC attention (adapted from the public GhostNetV2 implementation,
                   Tang et al., NeurIPS 2022).  GhostStageV2 is a thin wrapper that stacks n of them so that a
                   yaml line can replace one C3k2 stage.
 - DySample      : official implementation, https://github.com/tiny-smart/dysample (Liu et al., ICCV 2023).
 - ASTF          : Adaptive Small-Target Fusion, implements Eqs. 10-15 of the paper; extra `mode` values implement the
                   control operators of Table 5 (noprior / learned / concat1x1 / se / cbam).
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics.nn.modules.conv import Conv, CBAM

__all__ = ["GhostModuleV2", "GhostStageV2", "DySample", "ASTF"]


# ----------------------------------------------------------------------------------------------- GhostNetV2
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


# ----------------------------------------------------------------------------------------------- DySample (official)
def normal_init(module, mean=0, std=1, bias=0):
    if hasattr(module, 'weight') and module.weight is not None:
        nn.init.normal_(module.weight, mean, std)
    if hasattr(module, 'bias') and module.bias is not None:
        nn.init.constant_(module.bias, bias)


def constant_init(module, val, bias=0):
    if hasattr(module, 'weight') and module.weight is not None:
        nn.init.constant_(module.weight, val)
    if hasattr(module, 'bias') and module.bias is not None:
        nn.init.constant_(module.bias, bias)


class DySample(nn.Module):
    def __init__(self, in_channels, scale=2, style='lp', groups=4, dyscope=False):
        super().__init__()
        self.scale = scale
        self.style = style
        self.groups = groups
        assert style in ['lp', 'pl']
        if style == 'pl':
            assert in_channels >= scale ** 2 and in_channels % scale ** 2 == 0
        assert in_channels >= groups and in_channels % groups == 0

        if style == 'pl':
            in_channels = in_channels // scale ** 2
            out_channels = 2 * groups
        else:
            out_channels = 2 * groups * scale ** 2

        self.offset = nn.Conv2d(in_channels, out_channels, 1)
        normal_init(self.offset, std=0.001)
        if dyscope:
            self.scope = nn.Conv2d(in_channels, out_channels, 1, bias=False)
            constant_init(self.scope, val=0.)

        self.register_buffer('init_pos', self._init_pos())

    def _init_pos(self):
        h = torch.arange((-self.scale + 1) / 2, (self.scale - 1) / 2 + 1) / self.scale
        return torch.stack(torch.meshgrid([h, h])).transpose(1, 2).repeat(1, self.groups, 1).reshape(1, -1, 1, 1)

    def sample(self, x, offset):
        B, _, H, W = offset.shape
        offset = offset.view(B, 2, -1, H, W)
        coords_h = torch.arange(H) + 0.5
        coords_w = torch.arange(W) + 0.5
        coords = torch.stack(torch.meshgrid([coords_w, coords_h])
                             ).transpose(1, 2).unsqueeze(1).unsqueeze(0).type(x.dtype).to(x.device)
        normalizer = torch.tensor([W, H], dtype=x.dtype, device=x.device).view(1, 2, 1, 1, 1)
        coords = 2 * (coords + offset) / normalizer - 1
        coords = F.pixel_shuffle(coords.view(B, -1, H, W), self.scale).view(
            B, 2, -1, self.scale * H, self.scale * W).permute(0, 2, 3, 4, 1).contiguous().flatten(0, 1)
        return F.grid_sample(x.reshape(B * self.groups, -1, H, W), coords, mode='bilinear',
                             align_corners=False, padding_mode="border").view(B, -1, self.scale * H, self.scale * W)

    def forward_lp(self, x):
        if hasattr(self, 'scope'):
            offset = self.offset(x) * self.scope(x).sigmoid() * 0.5 + self.init_pos
        else:
            offset = self.offset(x) * 0.25 + self.init_pos
        return self.sample(x, offset)

    def forward_pl(self, x):
        x_ = F.pixel_shuffle(x, self.scale)
        if hasattr(self, 'scope'):
            offset = F.pixel_unshuffle(self.offset(x_) * self.scope(x_).sigmoid(), self.scale) * 0.5 + self.init_pos
        else:
            offset = F.pixel_unshuffle(self.offset(x_), self.scale) * 0.25 + self.init_pos
        return self.sample(x, offset)

    def forward(self, x):
        if self.style == 'pl':
            return self.forward_pl(x)
        return self.forward_lp(x)


# ----------------------------------------------------------------------------------------------- ASTF
class _SE(nn.Module):
    def __init__(self, c, r=16):
        super().__init__()
        self.fc = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(c, max(c // r, 4), 1), nn.SiLU(),
                                nn.Conv2d(max(c // r, 4), c, 1), nn.Sigmoid())

    def forward(self, x):
        return x * self.fc(x)


class ASTF(nn.Module):
    """Adaptive Small-Target Fusion.  Input: [Fd, Fs] (deep upsampled stream, shallow detail stream).

    mode='astf'     : D=|Fs-AvgPool_k(Fs)| (Eq.10), d=sigmoid(Conv1x1^{C->1}(D)) (Eq.11),
                      Z=SiLU(Conv1x1^{(2C+1)->C/r}(Concat(Fd,Fs,d))) (Eq.12), G=sigmoid(Conv1x1^{C/r->C}(Z)) (Eq.13),
                      F_fused=G*Fs+(1-G)*Fd (Eq.14), F_out=F_fused+Conv3x3(F_fused) (Eq.15).
    Control operators for Table 5 (all keep the same residual refinement of Eq.15):
    mode='noprior'  : same gate but without d (input Concat(Fd,Fs), 2C channels)
    mode='learned'  : D replaced by a learnable 3x3 depthwise conv of Fs (learned contrast estimator)
    mode='concat1x1': F_fused = Conv1x1(Concat(Fd,Fs))
    mode='se'/'cbam': F_fused = Conv1x1(SE/CBAM(Concat(Fd,Fs)))
    If Fd and Fs have different channel numbers, Fd is aligned to Fs by a 1x1 conv.
    """

    def __init__(self, c_d, c_s, mode="astf", k=3, r=4):
        super().__init__()
        c = c_s
        self.mode, self.k = mode, k
        self.align = nn.Identity() if c_d == c_s else Conv(c_d, c_s, 1, 1)
        if mode in ("astf", "learned"):
            if mode == "learned":
                self.est = nn.Conv2d(c, c, 3, 1, 1, groups=c, bias=False)  # learned contrast estimator
            self.sal = nn.Conv2d(c, 1, 1)  # C -> 1
            self.g1 = Conv(2 * c + 1, max(c // r, 4), 1, 1)  # Conv1x1 + BN + SiLU
            self.g2 = nn.Conv2d(max(c // r, 4), c, 1)
        elif mode == "noprior":
            self.g1 = Conv(2 * c, max(c // r, 4), 1, 1)
            self.g2 = nn.Conv2d(max(c // r, 4), c, 1)
        elif mode == "concat1x1":
            self.fuse = Conv(2 * c, c, 1, 1)
        elif mode == "se":
            self.att = _SE(2 * c)
            self.fuse = Conv(2 * c, c, 1, 1)
        elif mode == "cbam":
            self.att = CBAM(2 * c)
            self.fuse = Conv(2 * c, c, 1, 1)
        else:
            raise ValueError(f"unknown ASTF mode {mode}")
        self.refine = Conv(c, c, 3, 1)  # Conv3x3 (+BN+SiLU) used in Eq.15
        self.last_maps = None  # (d, G) of the last forward pass, for saliency / gate visualisation

    def forward(self, x):
        fd, fs = x
        fd = self.align(fd)
        m = self.mode
        if m in ("astf", "learned", "noprior"):
            if m == "noprior":
                z = self.g1(torch.cat([fd, fs], 1))
                d = None
            else:
                if m == "astf":
                    dev = (fs - F.avg_pool2d(fs, self.k, 1, self.k // 2, count_include_pad=False)).abs()  # Eq.10
                else:
                    dev = self.est(fs)
                d = torch.sigmoid(self.sal(dev))  # Eq.11
                z = self.g1(torch.cat([fd, fs, d], 1))  # Eq.12
            g = torch.sigmoid(self.g2(z))  # Eq.13
            fused = g * fs + (1 - g) * fd  # Eq.14
            if not self.training:
                self.last_maps = (d, g)
        elif m == "concat1x1":
            fused = self.fuse(torch.cat([fd, fs], 1))
        else:  # se / cbam
            fused = self.fuse(self.att(torch.cat([fd, fs], 1)))
        return fused + self.refine(fused)  # Eq.15
